"""
Azure OpenAI LLM Service for Chat Completions.

Uses Azure OpenAI API with bearer token authentication.
Based on: src/missing_info/core/llm_service.py

Features:
- Azure OpenAI integration with authentication
- Bearer token management for enterprise environments
- Retry handling for robustness
- JSON response formatting
- Connection pooling with httpx
- Async/await support
"""

import asyncio
import httpx
import json
import logging
import os
import time
import ssl
import aiohttp
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from azure.identity import ClientSecretCredential
from openai import AzureOpenAI, AsyncAzureOpenAI

from services.config import AzureConfig
from services.llm_usage_logger import write_llm_usage
from utils.retry import RetryHandler

from aws_lambda_powertools import Logger
logger = Logger(service="event-processor-v3-langgraph")


@dataclass
class LLMResponse:
    """Response from LLM query."""
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int





class LLMService:
    """
    Azure OpenAI LLM service for chat interactions.

    Example:
        # Initialize from config
        config = AzureConfig.from_secrets_manager("olympus-secrets")
        service = LLMService(config)

        # Chat completion
        response = await service.chat_completion([
            {"role": "system", "content": "You are a document analyzer."},
            {"role": "user", "content": "Extract fields from this text..."}
        ])        # Get result
        extracted_data = json.loads(response["content"])
    """

    def __init__(self, config: AzureConfig, cert_path: Optional[str] = None):
        """
        Initialize LLM Service.

        Args:
            config: AzureConfig instance with credentials
            cert_path: Optional path to certificate file for SSL verification
        """
        self.config = config
        self.config.validate()
        self.cert_path = cert_path or config.cert_path
        self._llm_app_id = config.client_id or "UNKNOWN"
        
        # Determine LLM provider from environment variable
        # self.llm_provider = os.environ.get("LLM_PROVIDER", "azure").lower()
        logger.info(f"LLM Provider selected: {self.config.llm_provider}")
        
        # Log certificate configuration for debugging
        logger.info(f"LLMService initialized with cert_path: {self.cert_path}")
        logger.info(f"Config cert_path: {config.cert_path}")
        try: 
            print(os.listdir("/function/certs"))
        except Exception as e:
            logger.error(f"Error listing /function/certs: {e}")
        try:        
            print("***")
            # print(os.listdir("/function"))
        except Exception as e:
            logger.error(f"Error listing /function: {e}")
        try:        
            print("***")
            # print(os.listdir("/"))
        except Exception as e:
            logger.error(f"Error listing certificate directories: {e}")
        # Check if certificate file exists
        if self.cert_path:
            cert_exists = os.path.exists(self.cert_path)
            logger.info(f"Certificate file exists at {self.cert_path}: {cert_exists}")
            if not cert_exists:
                logger.warning(f"Certificate file NOT FOUND at {self.cert_path}")
        else:
            logger.warning("No certificate path configured - SSL verification will use system defaults")

        # Azure AD credential
        self._credential = ClientSecretCredential(
            tenant_id=config.tenant_id,
            client_id=config.client_id,
            client_secret=config.client_secret,
        )

        # Retry handler
        self._retry_handler = RetryHandler(
            max_retries=config.max_retries,
            initial_delay=0.5,
            max_delay=10.0,
        )
    
        # Initialize based on provider
        if self.config.llm_provider == "bedrock":
            # Initialize Bedrock client
            logger.info("Initializing AWS Bedrock client")
            self.token = self._init_bedrock_client()
        else:
        #     # Initialize Azure OpenAI client (default)
            logger.info("Initializing Azure OpenAI client")
            self._token = self._get_bearer_token()
            logger.info(f"Obtained bearer token with expires_in: {self._token['expires_in']} seconds")
            self._httpx_client = self._create_httpx_client()
            self._client = self._create_azure_openai_client()
            self._async_client = self._create_async_azure_openai_client()
            logger.info("Azure OpenAI client initialized successfully", extra={
                "azure_async_object" : str(self._async_client),
                "azure_sync_object" : str(self._client)})

    @classmethod
    def from_env(cls, env_path: Optional[str] = None, cert_path: Optional[str] = None):
        """
        Create service from .env file.

        Args:
            env_path: Optional path to .env file
            cert_path: Optional path to certificate file

        Returns:
            LLMService instance
        """
        config = AzureConfig.from_env(env_path)
        return cls(config, cert_path)

    @classmethod
    def from_secrets_manager(
        cls,
        secret_name: str,
        region_name: str = "us-east-1",
        cert_path: Optional[str] = None
    ):
        """
        Create service from AWS Secrets Manager.

        Args:
            secret_name: Name or ARN of the secret
            region_name: AWS region
            cert_path: Optional path to certificate file

        Returns:
            LLMService instance
        """
        config = AzureConfig.from_secrets_manager(secret_name, region_name)
        return cls(config, cert_path)

    def _get_bearer_token(self) -> Dict[str, Any]:
        """
        Get bearer token using ClientSecretCredential.

        Returns:
            Token dictionary with access_token and metadata
        """
        # Use correct Azure AD scope
        token = self._credential.get_token(self.config.scope)
        return {
            'access_token': token.token,
            'token_type': 'Bearer',            
            'expires_in': int((token.expires_on - 1637179200)),  # Convert to seconds from epoch
        }

    def _init_azure_client(self):
        """Initialize Azure OpenAI client."""
        logger.info("Initializing Azure OpenAI client")
        self._token = self._get_bearer_token()
        self._httpx_client = self._create_httpx_client()
        self._client = self._create_azure_openai_client()
        self._async_client = self._create_async_azure_openai_client()
        self._bedrock_engine = None

    def _init_bedrock_client(self):
        """Initialize AWS Bedrock client."""
        logger.info("Initializing AWS Bedrock client")
        
        # Get Bedrock-specific configuration from environment
        aigw_endpoint = os.environ.get("BEDROCK_ENDPOINT")
        bedrock_model = os.environ.get("BEDROCK_DEPLOYMENT")
        
        if not aigw_endpoint:
            raise ValueError("BEDROCK_ENDPOINT environment variable is required for Bedrock provider")
        if not bedrock_model:
            raise ValueError("BEDROCK_DEPLOYMENT environment variable is required for Bedrock provider")
        
        # Get token for Bedrock (uses Azure AD for Gateway auth)
        token = self._get_bearer_token()
        return token
        

    def get_bearer_token(self) -> Dict[str, Any]:
        """
        Get current bearer token.

        Returns:
            Token dictionary with access_token and metadata
        """
        return self._token

    def _create_httpx_client(self) -> httpx.Client:
        """
        Create httpx client with SSL configuration.

        Returns:
            httpx.Client instance
        """
        verify = self.cert_path if self.cert_path else True
        logger.info(f"Creating LLM httpx client with SSL verify: {verify}")
        return httpx.Client(
            verify=verify,
            timeout=httpx.Timeout(self.config.timeout_seconds),
            headers={"x-adp-adpchat-agent-trace-id": "Olympus AIGI"}
        )

    def _create_azure_openai_client(self) -> AzureOpenAI:
        """
        Create Azure OpenAI client (sync).

        Returns:
            AzureOpenAI instance
        """
        return AzureOpenAI(
            api_version=self.config.openai_api_version,
            azure_endpoint=self.config.openai_endpoint,
            api_key=self._token['access_token'],
            http_client=self._httpx_client,
        )

    def _create_async_azure_openai_client(self) -> AsyncAzureOpenAI:
        """
        Create Azure OpenAI client (async).

        Returns:
            AsyncAzureOpenAI instance
        """
        # Create async httpx client
        verify = self.cert_path if self.cert_path else True
        logger.info(f"Creating async LLM httpx client with SSL verify: {verify}")
        async_httpx_client = httpx.AsyncClient(
            verify=verify,
            timeout=httpx.Timeout(self.config.timeout_seconds),
            headers={"x-adp-adpchat-agent-trace-id": "Olympus AIGI"}
        )
        
        return AsyncAzureOpenAI(            
            api_version=self.config.openai_api_version,
            azure_endpoint=self.config.openai_endpoint,
            api_key=self._token['access_token'],
            http_client=async_httpx_client,
        )

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 5000,
        response_format={"type": "text"},
        job_id: Optional[str] = None,
        purpose: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Create a chat completion using configured LLM provider (Azure or Bedrock).

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            model: Model name (default: from config deployment)
            temperature: Sampling temperature (0.0 = deterministic)
            max_tokens: Maximum tokens to generate
            response_format: Response format ("json_object" or "text")
            job_id: Job this call belongs to (stored in the usage log)
            purpose: Flow/feature making the call (stored as llm_purpose)

        Returns:
            Response dictionary with content and metadata:
            {
                "content": "...",
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, ...},
                "model": "gpt-4",
                "finish_reason": "stop"
            }

        Raises:
            Exception: If LLM API call fails after retries
        """
        # Route to appropriate provider
        model_name = model or self.config.openai_deployment
        async def _completion():
            # Build request parameters
            params = {
                "model": model_name,
                "messages": messages,
                "temperature": 0.1
            }
            
            # Use max_completion_tokens for newer API versions (2024+)
            # Fall back to max_tokens for older versions
            # if self.config.openai_api_version >= "2024-02-01":
            #     params["max_completion_tokens"] = max_tokens
            # else:
            #     params["max_tokens"] = max_tokens

            # Add response format if specified
            if response_format == "json_object":
                params["response_format"] = {"type": "json_object"}

            # Make API call
            response = await self._async_client.chat.completions.create(**params)

            return {
                "content": response.choices[0].message.content,
                "usage": response.usage.model_dump() if response.usage else None,
                "model": response.model,
                "finish_reason": response.choices[0].finish_reason
            }

        # Use retry handler for robust completions, capturing usage for cost tracking
        provider = getattr(self.config, "llm_provider", "azure")
        _t0 = time.perf_counter()
        try:
            result = await self._retry_handler.execute_async(
                _completion,
                error_message="Azure OpenAI Chat Completion"
            )
        except Exception:
            # Log the failed call (best-effort) then re-raise unchanged
            write_llm_usage(
                None,
                job_id=job_id,
                llm_app_id=self._llm_app_id,
                provider=provider,
                purpose=purpose,
                status="FAILED",
                duration_ms=(time.perf_counter() - _t0) * 1000,
            )
            raise

        write_llm_usage(
            result,
            job_id=job_id,
            llm_app_id=self._llm_app_id,
            provider=provider,
            purpose=purpose,
            status="SUCCESS",
            duration_ms=(time.perf_counter() - _t0) * 1000,
        )
        return result

    async def _chat_completion_azure(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 5000,
        response_format={"type": "text"}
    ) -> Dict[str, Any]:
        """Azure OpenAI chat completion implementation."""
        model_name = model or self.config.openai_deployment
        
        async def _completion():
            # Build request parameters
            params = {
                "model": model_name,
                 "messages": messages,
                 "temperature": 0.1
            }
            
            # Use max_completion_tokens for newer API versions (2024+)
            # Fall back to max_tokens for older versions
            # if self.config.openai_api_version >= "2024-02-01":
            #     params["max_completion_tokens"] = max_tokens
            # else:
            #     params["max_tokens"] = max_tokens

            # Add response format if specified
            if response_format == "json_object":
                params["response_format"] = {"type": "json_object"}

            # Make API call
            response = await self._async_client.chat.completions.create(**params)

            return {
                "content": response.choices[0].message.content,
                "usage": response.usage.model_dump() if response.usage else None,
                "model": response.model,
                "finish_reason": response.choices[0].finish_reason
            }

        # Use retry handler for robust completions
        return await self._retry_handler.execute_async(
            _completion,
            error_message="Azure OpenAI Chat Completion"
        )

    async def _chat_completion_bedrock(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 5000,
        response_format={"type": "text"}
    ) -> Dict[str, Any]:
        """AWS Bedrock chat completion implementation."""
        async def _completion():
            return await self._bedrock_engine.chat_completion(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format
            )

        # Use retry handler for robust completions
        return await self._retry_handler.execute_async(
            _completion,
            error_message="AWS Bedrock Chat Completion"
        )

    def chat_completion_sync(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 4000,
        response_format: Optional[str] = "json_object"
    ) -> Dict[str, Any]:
        """
        Create a chat completion using Azure OpenAI (sync wrapper).

        Note: This is a sync wrapper around the async method.
        For better performance in Lambda, use chat_completion() directly.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            model: Model name (default: from config deployment)
            temperature: Sampling temperature (0.0 = deterministic)
            max_tokens: Maximum tokens to generate
            response_format: Response format ("json_object" or "text")

        Returns:
            Response dictionary with content and metadata
        """
        return asyncio.run(
            self.chat_completion(messages, model, temperature, max_tokens, response_format)
        )

    async def extract_structured_data(
        self,
        text: str,
        fields: List[str],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Extract structured data from text using LLM.

        This is a convenience method for field extraction tasks.

        Args:
            text: Text to extract data from
            fields: List of field names to extract
            system_prompt: Optional custom system prompt
            model: Model name (default: from config)

        Returns:
            Dictionary with extracted field values
        """
        # Build default system prompt if not provided
        if not system_prompt:
            system_prompt = (
                "You are an expert document analyzer. "
                "Extract the requested fields from the provided text. "
                "Return ONLY valid JSON with the exact field names as keys. "
                "Use null for missing fields."
            )

        # Build user prompt
        user_prompt = f"""
Extract the following fields from the text:
{', '.join(fields)}

Text:
{text}

Return JSON format:
{{
  "{fields[0]}": "value or null",
  ...
}}
"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        # Call LLM
        response = await self.chat_completion(messages, model=model)

        # Parse JSON response
        try:
            return json.loads(response["content"])
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse LLM response as JSON: {e}\nResponse: {response['content']}")

    def close(self):
        """Close HTTP clients and release connections."""
        if self.llm_provider == "azure":
            if self._httpx_client:
                self._httpx_client.close()
                self._httpx_client = None
            
            # Close async client if it exists
            if hasattr(self, '_async_client') and self._async_client:
                # AsyncAzureOpenAI doesn't have a direct close method, 
                # but closing the httpx client handles it
                pass
            
            self._client = None
            self._async_client = None
        # Bedrock uses aiohttp sessions which auto-close

    async def aclose(self):
        """Close HTTP clients and release connections (async)."""
        if self.llm_provider == "azure":
            if hasattr(self, '_async_client') and self._async_client:
                await self._async_client.close()
                self._async_client = None
            
            if self._httpx_client:
                self._httpx_client.close()
                self._httpx_client = None
            
            self._client = None
        # Bedrock uses aiohttp sessions which auto-close

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.aclose()
