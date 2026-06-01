"""
Azure Redaction Service for PII Detection and Masking.

Uses Azure Text Analytics API for AI-powered PII detection.
Based on: src/missing_info/core/redaction_service.py

Features:
- AI-powered PII detection via Azure Text Analytics
- Async/await for high performance
- Automatic text chunking for large documents (>5000 chars)
- Token-based redaction/unredaction
- Retry logic with exponential backoff
- Multi-language support
"""

import asyncio
import hashlib
import time
from typing import List, Optional, Dict, Any
from azure.identity import ClientSecretCredential
from azure.ai.textanalytics.aio import TextAnalyticsClient
from azure.core.exceptions import AzureError

from models.redaction_models import RedactionResult, RedactionToken, PIICategory
from services.config import AzureConfig
from utils.retry import RetryHandler

# PII categories to detect and redact
PII_CATEGORIES = [
    "PhoneNumber",
    "Person",
    "InternationalBankingAccountNumber",
    "IPAddress",
    "DateTime",
    "EUSocialSecurityNumber",
    "FRSocialSecurityNumber",
    "ESSocialSecurityNumber",
    "CHSocialSecurityNumber",
    "USSocialSecurityNumber",
    "UKDriversLicenseNumber",
    "UKNationalInsuranceNumber",
    "UKNationalHealthNumber",
    "USUKPassportNumber",
    "USBankAccountNumber",
    "INPermanentAccount",
    "INUniqueIdentificationNumber",
    "URL",
    "Email",
    "CreditCardNumber"
]

class AzureRedactionService:
    """
    Azure-based PII redaction service using Text Analytics API.

    Example:
        # Initialize
        config = AzureConfig.from_secrets_manager("olympus-secrets")
        service = AzureRedactionService(config)

        # Redact text (async)
        result = await service.redact_async("Contact: john@example.com")

        # Unmask redacted text
        original = result.unmask()

        # Close when done
        await service.close()
    """

    # Azure Text Analytics API limits
    MAX_DOCUMENT_SIZE = 4900  # Maximum characters per document (conservative limit)
    CHUNK_OVERLAP = 200       # Overlap between chunks to avoid splitting entities

    def __init__(self, config: AzureConfig):
        """
        Initialize Azure Redaction Service.

        Args:
            config: AzureConfig instance with credentials
        """
        self.config = config
        self.config.validate()

        # Azure AD credential
        self._credential = ClientSecretCredential(
            tenant_id=config.tenant_id,
            client_id=config.client_id,
            client_secret=config.client_secret,
        )

        # Azure Text Analytics client (lazy initialization)
        self._client: Optional[TextAnalyticsClient] = None

        # Retry handler
        self._retry_handler = RetryHandler(
            max_retries=config.max_retries,
            initial_delay=0.5,
            max_delay=10.0,
        )

        # Token storage for unmasking
        self._token_store: Dict[str, RedactionToken] = {}

    @classmethod
    def from_env(cls, env_path: Optional[str] = None) -> "AzureRedactionService":
        """
        Create service from .env file.

        Args:
            env_path: Optional path to .env file

        Returns:
            AzureRedactionService instance
        """
        config = AzureConfig.from_env(env_path)
        return cls(config)

    @classmethod
    def from_secrets_manager(
        cls, 
        secret_name: str, 
        region_name: str = "us-east-1"
    ) -> "AzureRedactionService":
        """
        Create service from AWS Secrets Manager.

        Args:
            secret_name: Name or ARN of the secret
            region_name: AWS region

        Returns:
            AzureRedactionService instance
        """
        config = AzureConfig.from_secrets_manager(secret_name, region_name)
        return cls(config)

    def _get_client(self) -> TextAnalyticsClient:
        """
        Get or create Azure Text Analytics client.
        Uses lazy initialization for better performance.

        Returns:
            TextAnalyticsClient instance
        """
        if self._client is None:
            self._client = TextAnalyticsClient(
                endpoint=self.config.text_analytics_endpoint,
                credential=self._credential,
            )
        return self._client

    def _split_text_into_chunks(self, text: str) -> List[Dict[str, Any]]:
        """
        Split large text into chunks that fit within Azure API limits.
        
        Args:
            text: Text to split
            
        Returns:
            List of chunks with metadata: [{"text": chunk, "start_offset": int}, ...]
        """
        if len(text) <= self.MAX_DOCUMENT_SIZE:
            return [{"text": text, "start_offset": 0}]
        
        chunks = []
        start = 0
        
        while start < len(text):
            # Calculate end position
            end = min(start + self.MAX_DOCUMENT_SIZE, len(text))
            
            # If not at the end of text, try to find a good break point
            if end < len(text):
                # Look for sentence endings within the overlap region
                break_point = end - self.CHUNK_OVERLAP
                sentence_endings = ['.', '!', '?', '\n\n']
                
                best_break = break_point
                for i in range(end - 1, break_point, -1):
                    if text[i] in sentence_endings:
                        best_break = i + 1
                        break
                
                end = best_break
            
            chunk_text = text[start:end]
            if chunk_text.strip():  # Only add non-empty chunks
                chunks.append({
                    "text": chunk_text,
                    "start_offset": start
                })
            
            start = end
        
        return chunks

    def _merge_chunk_entities(
        self, 
        chunks: List[Dict[str, Any]], 
        chunk_entities: List[List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        """
        Merge entities from multiple chunks, adjusting offsets and removing duplicates.
        
        Args:
            chunks: List of chunk metadata
            chunk_entities: List of entity lists, one per chunk
            
        Returns:
            Merged list of entities with global offsets
        """
        merged_entities = []
        seen_entities = set()
        
        for chunk_data, entities in zip(chunks, chunk_entities):
            chunk_start = chunk_data["start_offset"]
            
            for entity in entities:
                # Adjust offset to global position
                global_offset = entity["offset"] + chunk_start
                global_end = global_offset + entity["length"]
                
                # Create a unique key for deduplication
                entity_key = (entity["text"], global_offset, entity["category"])
                
                if entity_key not in seen_entities:
                    seen_entities.add(entity_key)
                    
                    # Create adjusted entity
                    adjusted_entity = entity.copy()
                    adjusted_entity["offset"] = global_offset
                    
                    merged_entities.append(adjusted_entity)
        
        return merged_entities

    async def detect_pii(self, text: str, language: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Detect PII entities using Azure Text Analytics AI.
        Handles large texts by chunking them automatically.

        Args:
            text: Text to analyze
            language: Language code (default: from config)

        Returns:
            List of detected PII entities with metadata

        Raises:
            AzureError: If Azure API call fails after retries
        """
        if not text:
            return []

        language_code = language or self.config.language

        # Check if text needs chunking
        if len(text) <= self.MAX_DOCUMENT_SIZE:
            return await self._detect_pii_single(text, language_code)
        else:
            return await self._detect_pii_chunked(text, language_code)

    async def _detect_pii_single(self, text: str, language: str) -> List[Dict[str, Any]]:
        """
        Detect PII in a single text chunk.
        
        Args:
            text: Text to analyze (must be within size limits)
            language: Language code
            
        Returns:
            List of detected PII entities
        """
        async def _detect():
            client = self._get_client()
            response = await client.recognize_pii_entities(
                documents=[{"id": "1", "language": language, "text": text}],
                language=language,
            )

            entities = []
            for doc in response:
                if not doc.is_error:
                    for entity in doc.entities:
                        entities.append({
                            "text": entity.text,
                            "category": entity.category,
                            "subcategory": getattr(entity, "subcategory", None),
                            "confidence_score": entity.confidence_score,
                            "offset": entity.offset,
                            "length": entity.length,
                        })
                else:
                    raise AzureError(f"Azure API error: {doc.error}")

            return entities

        # Use retry handler for robust detection
        return await self._retry_handler.execute_async(
            _detect, 
            error_message="PII Detection"
        )

    async def _detect_pii_chunked(self, text: str, language: str) -> List[Dict[str, Any]]:
        """
        Detect PII in large text by processing chunks.
        
        Args:
            text: Large text to analyze
            language: Language code
            
        Returns:
            List of detected PII entities with adjusted offsets
        """
        # Split text into manageable chunks
        chunks = self._split_text_into_chunks(text)
        
        # Process chunks in parallel (with limits)
        semaphore = asyncio.Semaphore(5)  # Limit concurrent chunk processing
        
        async def process_chunk(chunk_data):
            async with semaphore:
                return await self._detect_pii_single(chunk_data["text"], language)
        
        # Process all chunks
        chunk_results = await asyncio.gather(
            *[process_chunk(chunk) for chunk in chunks],
            return_exceptions=False
        )
        
        # Merge results and adjust offsets
        return self._merge_chunk_entities(chunks, chunk_results)

    async def redact_async(
        self,
        text: str,
        language: Optional[str] = None,
        store_tokens: bool = True,
        min_confidence: float = 0.0,
    ) -> RedactionResult:
        """
        Redact PII from text using Azure AI (async).

        Args:
            text: Text to redact
            language: Language code (default: from config)
            store_tokens: Whether to store tokens for later unmasking
            min_confidence: Minimum confidence score (0.0 to 1.0)

        Returns:
            RedactionResult with redacted text and tokens
        """
        start_time = time.time()

        if not text:
            return RedactionResult(redacted_text="", tokens=[])

        # Step 1: Detect PII using Azure AI
        entities = await self.detect_pii(text, language)

        # Filter by confidence
        if min_confidence > 0.5:
            entities = [e for e in entities if e["confidence_score"] >= min_confidence]

        # Step 2: Redact locally based on AI detection
        result = self._redact_with_entities(text, entities)

        # Store tokens if requested
        if store_tokens:
            for token in result.tokens:
                self._token_store[token.token_id] = token

        # Add processing time
        result.processing_time_ms = (time.time() - start_time) * 1000

        return result

    def _redact_with_entities(
        self, text: str, entities: List[Dict[str, Any]]
    ) -> RedactionResult:
        """
        Redact text locally based on Azure AI detected entities.

        Args:
            text: Original text
            entities: Detected PII entities from Azure

        Returns:
            RedactionResult with redacted text and tokens
        """
        if not entities:
            return RedactionResult(redacted_text=text, tokens=[], original_text=text)

        # Sort entities by offset in reverse order
        # This allows replacement from end to start without position issues
        sorted_entities = sorted(entities, key=lambda e: e["offset"], reverse=True)

        redacted_text = text
        tokens = []

        for entity in sorted_entities:
            start = entity["offset"]
            end = start + entity["length"]
            original_value = entity["text"]
            category_str = entity["category"]
            subcategory = entity.get("subcategory")
            confidence = entity["confidence_score"]

            # Create unique token ID
            token_id_hash = hashlib.md5(
                f"{original_value}{start}{confidence}".encode()
            ).hexdigest()[:8]

            replacement = f"[{category_str.upper()}_{token_id_hash}]"

            # Map Azure category to PIICategory enum
            category = self._map_azure_category(category_str)

            # Create RedactionToken
            token = RedactionToken(
                token_id=replacement,
                original_value=original_value,
                category=category,
                start_pos=start,
                end_pos=end,
                confidence_score=confidence,
                subcategory=subcategory,
            )
            tokens.append(token)

            # Replace in text
            redacted_text = redacted_text[:start] + replacement + redacted_text[end:]

        return RedactionResult(
            redacted_text=redacted_text,
            tokens=tokens,
            original_text=text,
        )

    def _map_azure_category(self, category: str) -> PIICategory:
        """
        Map Azure PII category string to PIICategory enum.

        Args:
            category: Azure PII category string

        Returns:
            Corresponding PIICategory enum value
        """
        category_map = {
            "Email": PIICategory.EMAIL,
            "PhoneNumber": PIICategory.PHONE,
            "CreditCard": PIICategory.CREDIT_CARD,
            "IPAddress": PIICategory.IP_ADDRESS,
            "Person": PIICategory.PERSON,
            "Organization": PIICategory.ORGANIZATION,
            "Address": PIICategory.ADDRESS,
            "USSocialSecurityNumber": PIICategory.SSN,
            "SSN": PIICategory.SSN,
            "Date": PIICategory.DATE,
            "URL": PIICategory.URL,
            "Passport": PIICategory.PASSPORT,
            "DriverLicense": PIICategory.DRIVER_LICENSE,
            "BankAccount": PIICategory.BANK_ACCOUNT,
            "InternationalBankingAccountNumber": PIICategory.INTERNATIONAL_BANKING_ACCOUNT_NUMBER,
            "DateTime": PIICategory.DATE_TIME,
            "EUSocialSecurityNumber": PIICategory.EU_SOCIAL_SECURITY_NUMBER,
            "FRSocialSecurityNumber": PIICategory.FR_SOCIAL_SECURITY_NUMBER,
            "ESSocialSecurityNumber": PIICategory.ES_SOCIAL_SECURITY_NUMBER,
            "CHSocialSecurityNumber": PIICategory.CH_SOCIAL_SECURITY_NUMBER,
            "UKDriversLicenseNumber": PIICategory.UK_DRIVERS_LICENSE_NUMBER,
            "UKNationalInsuranceNumber": PIICategory.UK_NATIONAL_INSURANCE_NUMBER,
            "UKNationalHealthNumber": PIICategory.UK_NATIONAL_HEALTH_NUMBER,
            "USUKPassportNumber": PIICategory.US_UK_PASSPORT_NUMBER,
            "USBankAccountNumber": PIICategory.US_BANK_ACCOUNT_NUMBER,
            "INPermanentAccount": PIICategory.IN_PERMANENT_ACCOUNT,
            "INUniqueIdentificationNumber": PIICategory.IN_UNIQUE_IDENTIFICATION_NUMBER,
            "CreditCardNumber": PIICategory.CREDIT_CARD_NUMBER,
        }

        return category_map.get(category, PIICategory.CUSTOM)

    async def redact_batch_async(
        self,
        texts: List[str],
        language: Optional[str] = None,
        store_tokens: bool = True,
        min_confidence: float = 0.0,
        max_concurrent: int = 10,
    ) -> List[RedactionResult]:
        """
        Redact multiple texts in parallel (async).

        Args:
            texts: List of texts to redact
            language: Language code (default: from config)
            store_tokens: Whether to store tokens for later unmasking
            min_confidence: Minimum confidence score (0.0 to 1.0)
            max_concurrent: Maximum concurrent requests to Azure

        Returns:
            List of RedactionResults
        """
        if not texts:
            return []

        # Use semaphore to limit concurrent requests
        semaphore = asyncio.Semaphore(max_concurrent)

        async def redact_with_semaphore(text: str) -> RedactionResult:
            async with semaphore:
                return await self.redact_async(text, language, store_tokens, min_confidence)

        # Process all texts concurrently (with limit)
        results = await asyncio.gather(
            *[redact_with_semaphore(text) for text in texts],
            return_exceptions=False,
        )

        return results

    def get_token_map(self) -> Dict[str, str]:
        """
        Get mapping of token IDs to original values.

        Returns:
            Dictionary mapping token IDs to original values
        """
        return {
            token_id: token.original_value 
            for token_id, token in self._token_store.items()
        }

    def clear_token_store(self) -> None:
        """Clear the stored tokens."""
        self._token_store.clear()

    async def close(self) -> None:
        """Close Azure client and release connections."""
        if self._client:
            await self._client.close()
            self._client = None

    async def __aenter__(self) -> "AzureRedactionService":
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.close()
