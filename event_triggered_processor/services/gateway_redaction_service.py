"""
Gateway-based Redaction Service for PII Detection.

Uses HTTP API Gateway instead of Azure SDK for better network compatibility.
This is a drop-in replacement for AzureRedactionService that works in
network-restricted environments.

Features:
- HTTP-based API calls (no Azure SDK required)
- Same interface as AzureRedactionService
- Automatic text chunking for large documents
- Token-based redaction/unredaction
- Retry logic with exponential backoff
- Multi-language support
"""

import asyncio
import hashlib
import logging
import os
import time
import httpx
from typing import List, Optional, Dict, Any

from models.redaction_models import RedactionResult, RedactionToken, PIICategory
from services.config import AzureConfig
from utils.retry import RetryHandler

from aws_lambda_powertools import Logger
logger = Logger(service="event-processor-v3-langgraph")

PII_CATEGORIES = [
    "PhoneNumber",
    "Person",
    "InternationalBankingAccountNumber",
    # "IPAddress",
    # "DateTime",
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

class GatewayRedactionService:
    """
    Gateway-based PII redaction service using HTTP API.
    Drop-in replacement for AzureRedactionService.
    
    Example:
        # Initialize with gateway configuration
        config = AzureConfig.from_env()
        config.use_gateway = True
        config.gateway_endpoint = "https://acgw.langservice.../..."
        config.gateway_api_key = "your-api-key"
        
        service = GatewayRedactionService(config)
          # Use same interface as AzureRedactionService
        result = await service.redact_async("Contact: john@example.com")
        
        await service.close()
    """

    MAX_DOCUMENT_SIZE = 4900
    CHUNK_OVERLAP = 200

    def __init__(self, config: AzureConfig):
        """
        Initialize Gateway Redaction Service.
        
        Args:
            config: AzureConfig with gateway_endpoint and gateway_api_key
        
        Raises:
            ValueError: If gateway configuration is missing
        """
        self.config = config
        
        # Validate gateway configuration
        if not config.gateway_endpoint:
            raise ValueError("gateway_endpoint is required for GatewayRedactionService")
        if not config.gateway_api_key:
            raise ValueError("gateway_api_key is required for GatewayRedactionService")
        
        self.gateway_endpoint = config.gateway_endpoint
        self.gateway_api_key = config.gateway_api_key
        self.cert_path = config.cert_path
        
        # Log initialization
        logger.info(f"GatewayRedactionService initialized (internal gateway, no SSL verification)")
        
        # HTTP client (lazy initialization)
        self._http_client: Optional[httpx.AsyncClient] = None
        
        # Retry handler
        self._retry_handler = RetryHandler(
            max_retries=config.max_retries,
            initial_delay=0.5,
            max_delay=10.0,
        )
        
        # Token storage for unmasking
        self._token_store: Dict[str, RedactionToken] = {}
        
        # Consistent masking: track unique values and assign sequential IDs
        # Format: {category: {original_value: sequential_id}}

        self._pii_value_map: Dict[str, Dict[str, int]] = {}
        self._pii_counters: Dict[str, int] = {}  # Track next ID per category
        
    def _get_client(self) -> httpx.AsyncClient:
        """
        Get or create HTTP client.
        Uses lazy initialization for better performance.
        """
        if self._http_client is None:
            # Gateway is internal - no SSL verification needed
            logger.info("Creating Gateway redaction httpx client with SSL verify: False (internal gateway)")
            self._http_client = httpx.AsyncClient(
                timeout=self.config.timeout_seconds,
                verify=False  # Internal gateway - no SSL verification needed
            )
        return self._http_client

    def _split_text_into_chunks(self, text: str) -> List[Dict[str, Any]]:
        """
        Split large text into chunks that fit within API limits.
        (Same implementation as AzureRedactionService)
        """
        if len(text) <= self.MAX_DOCUMENT_SIZE:
            return [{"text": text, "start_offset": 0}]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + self.MAX_DOCUMENT_SIZE, len(text))
            
            if end < len(text):
                break_point = end - self.CHUNK_OVERLAP
                sentence_endings = ['.', '!', '?', '\n\n']
                
                best_break = break_point
                for i in range(end - 1, break_point, -1):
                    if text[i] in sentence_endings:
                        best_break = i + 1
                        break
                
                end = best_break
            
            chunk_text = text[start:end]
            if chunk_text.strip():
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
        (Same implementation as AzureRedactionService)
        """
        merged_entities = []
        seen_entities = set()
        
        for chunk_data, entities in zip(chunks, chunk_entities):
            chunk_start = chunk_data["start_offset"]
            
            for entity in entities:
                global_offset = entity["offset"] + chunk_start
                entity_key = (entity["text"], global_offset, entity["category"])
                
                if entity_key not in seen_entities:
                    seen_entities.add(entity_key)
                    adjusted_entity = entity.copy()
                    adjusted_entity["offset"] = global_offset
                    merged_entities.append(adjusted_entity)
        
        return merged_entities

    async def detect_pii(self, text: str, language: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Detect PII entities using Gateway API.
        Handles large texts by chunking them automatically.
        """
        if not text:
            return []

        language_code = language or self.config.language

        if len(text) <= self.MAX_DOCUMENT_SIZE:
            return await self._detect_pii_single(text, language_code)
        else:
            return await self._detect_pii_chunked(text, language_code)

    async def _detect_pii_single(self, text: str, language: str) -> List[Dict[str, Any]]:
        """
        Detect PII via Gateway API for single text chunk.
        """
        async def _detect():
            client = self._get_client()
            
            # Prepare Gateway API request
            payload = {
                "kind": "PiiEntityRecognition",
                "parameters": {
                    "modelVersion": "latest",
                    # "piiCategories": PII_CATEGORIES
                },
                "analysisInput": {
                    "documents": [
                        {
                            "id": "1",
                            "language": language,
                            "text": text
                        }
                    ]
                }
            }
            
            # Call Gateway API
            response = await client.post(
                self.gateway_endpoint,
                json=payload,
                headers={
                    "X-GATEWAY-API-KEY": self.gateway_api_key,
                    "Content-Type": "application/json"
                }
            )
            response.raise_for_status()
            result = response.json()

            # Parse Gateway API response format
            entities = []
            if "results" in result and "documents" in result["results"]:
                for doc in result["results"]["documents"]:
                    if not doc.get("errors"):  # Check for document-level errors
                        for entity in doc.get("entities", []):
                            if entity["category"] == "InternationalBankingAccountNumber":
                                # if IBAN contains space then be default take the first slice if the first slice is "IBAN" then take second slice
                                if " " in entity["text"]:
                                    iban_parts = entity["text"].split()
                                    if iban_parts[0].upper() == "IBAN" and len(iban_parts) > 1:
                                        entity["text"] = iban_parts[1]
                                    else:
                                        entity["text"] = iban_parts[0]
                            #only add entities that are in our defined PII categories list to ensure we only redact expected types            
                            if entity["category"] in PII_CATEGORIES:
                                # Skip PhoneNumber entities with digit count != 10
                                if entity["category"] == "PhoneNumber":
                                    phone_len = len(entity["text"].strip())
                                    if phone_len != 10:
                                        continue
                                if entity["category"] == "InternationalBankingAccountNumber":
                                    bank_len = len(entity["text"].strip())
                                    if bank_len < 8:
                                        continue                 
                                entities.append({
                                    "text": entity["text"],
                                    "category": entity["category"],
                                    "subcategory": entity.get("subcategory"),
                                    "confidence_score": entity["confidenceScore"],
                                    "offset": entity["offset"],
                                    "length": entity["length"],
                                })
                    else:
                        # Log error but continue processing
                        errors = doc.get("errors", [])
                        error_msg = errors[0].get("message") if errors else "Unknown error"
                        raise Exception(f"Gateway API document error: {error_msg}")
            
            return entities

        return await self._retry_handler.execute_async(
            _detect,
            error_message="Gateway PII Detection"
        )

    async def _detect_pii_chunked(self, text: str, language: str) -> List[Dict[str, Any]]:
        """
        Detect PII in large text by processing chunks.
        """
        chunks = self._split_text_into_chunks(text)
        semaphore = asyncio.Semaphore(5)
        
        async def process_chunk(chunk_data):
            async with semaphore:
                return await self._detect_pii_single(chunk_data["text"], language)
        
        chunk_results = await asyncio.gather(
            *[process_chunk(chunk) for chunk in chunks],
            return_exceptions=False
        )
        
        return self._merge_chunk_entities(chunks, chunk_results)

    async def redact_async_page_level(
        self,
        text: str,
        language: Optional[str] = None,
        store_tokens: bool = True,
        min_confidence: float = 0.0,
    ) -> RedactionResult:
        """
        Redact PII from text using Gateway API (async).
        (Same interface as AzureRedactionService)
        """
        start_time = time.time()

        if not text:
            return RedactionResult(redacted_text="", tokens=[])

        # Detect PII using Gateway API
        if isinstance(text, list):
            # text is a list of page texts; run detect_pii for each page asynchronously
            print("detecting pii's async for each page in document...")
            detect_pii_tasks = [self.detect_pii(page_text, language) for page_text in text]
            all_page_entities = await asyncio.gather(*detect_pii_tasks)
            # Flatten and deduplicate by normalized value.
            # If categories conflict for same value, prefer non-CUSTOM.
            # CUSTOM is kept only when no non-CUSTOM exists for that value.
            unique_entities_by_text = {}
            for page_entities in all_page_entities:
                for entity in page_entities:
                    normalized_text = entity["text"].lower().strip()
                    if normalized_text not in unique_entities_by_text:
                        unique_entities_by_text[normalized_text] = entity
                    else:
                        existing_entity = unique_entities_by_text[normalized_text]
                        existing_cat = (existing_entity.get("category") or "").upper()
                        current_cat = (entity.get("category") or "").upper()
                        existing_is_custom = existing_cat == "CUSTOM"
                        current_is_custom = current_cat == "CUSTOM"

                        if existing_is_custom and not current_is_custom:
                            unique_entities_by_text[normalized_text] = entity
            entities = list(unique_entities_by_text.values())
            print(f"here is the list of unique entities detected across all pages: {[e['text'] for e in entities]}")
        else:
            entities = await self.detect_pii(text, language)

        # Filter by confidence
        if min_confidence > 0.7:
            entities = [e for e in entities if e["confidence_score"] >= min_confidence]
            print(f"after filtering by confidence > {min_confidence}, entities: {[e['text'] for e in entities]}")

        # create a single string from list of page texts if input is list
        full_text_string = ""
        for page_text in text:
            full_text_string += page_text + "\n"
        # Redact locally based on API detection
        result = self._redact_with_entities(full_text_string, entities)

        # Store tokens if requested
        if store_tokens:
            for token in result.tokens:
                self._token_store[token.token_id] = token

        result.processing_time_ms = (time.time() - start_time) * 1000
        return result

    async def redact_async(
        self,
        text: List[str],
        language: Optional[str] = None,
        store_tokens: bool = True,
        min_confidence: float = 0.5,
    ) -> RedactionResult:
        """
        Redact PII from text using Gateway API (async).
        (Same interface as AzureRedactionService)
        """
        start_time = time.time()

        if not text:
            return RedactionResult(redacted_text="", tokens=[])

        # Detect PII using Gateway API
        entities = await self.detect_pii(text, language)

        # Filter by confidence
        if min_confidence > 0.3:
            entities = [e for e in entities if e["confidence_score"] >= min_confidence]

        # Redact locally based on API detection
        result = self._redact_with_entities(text, entities)

        # Store tokens if requested
        if store_tokens:
            for token in result.tokens:
                self._token_store[token.token_id] = token

        result.processing_time_ms = (time.time() - start_time) * 1000
        return result


    def _redact_with_entities(
        self, text: str, entities: List[Dict[str, Any]]
    ) -> RedactionResult:
        """
        Redact text locally based on Gateway API detected entities.
        Ensures each unique PII value is assigned only one category.
        If a value appears in multiple categories, prefer non-CUSTOM.
        """
        if not entities:
            return RedactionResult(redacted_text=text, tokens=[], original_text=text)

        # Deduplicate entities by normalized value.
        # If categories conflict, keep non-CUSTOM.
        # CUSTOM is kept only if no non-CUSTOM exists for that value.
        value_entity_map = {}
        for entity in entities:
            norm_value = entity["text"].lower().strip()
            cat_upper = (entity.get("category") or "").upper()

            if norm_value not in value_entity_map:
                value_entity_map[norm_value] = entity
            else:
                prev_entity = value_entity_map[norm_value]
                prev_cat_upper = (prev_entity.get("category") or "").upper()
                prev_is_custom = prev_cat_upper == "CUSTOM"
                curr_is_custom = cat_upper == "CUSTOM"

                if prev_is_custom and not curr_is_custom:
                    value_entity_map[norm_value] = entity

        deduped_entities = list(value_entity_map.values())
        sorted_entities = sorted(deduped_entities, key=lambda e: e["offset"], reverse=True)

        redacted_text = text
        tokens = []

        for entity in sorted_entities:
            start = entity["offset"]
            end = start + entity["length"]
            original_value = entity["text"]
            category_str = entity["category"]
            subcategory = entity.get("subcategory")
            confidence = entity["confidence_score"]

            # Get or create consistent token ID for this value
            replacement = self._get_consistent_token_id(category_str, original_value)

            category = self._map_azure_category(category_str)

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

            redacted_text = redacted_text[:start] + replacement + redacted_text[end:]

        return RedactionResult(
            redacted_text=redacted_text,
            tokens=tokens,
            original_text=text,
        )


    def _get_consistent_token_id(self, category: str, value: str) -> str:
        """
        Get or create a consistent token ID for a PII value, appending a 4-char UUID.
        Maps entity category to custom category names.
        Same values get same token ID across all tickets.
        
        Args:
            category: PII category (e.g., 'Email', 'PhoneNumber')
            value: The actual PII value
            
        Returns:
            Consistent token ID (e.g., '[PHONE_AB12]', '[EMAIL_1F3C]')
        """
        import uuid
        # Custom category mapping
        custom_category_map = {
            "PhoneNumber": "PHONE_",
            "Email": "EMAIL_",
            "CreditCardNumber": "CREDIT_CARD_",
            "IPAddress": "IP_ADDRESS_",
            "Person": "NAME_",
            "Organization": "ORG_",
            "Address": "ADDRESS_",
            "USSocialSecurityNumber": "SSN_",
            # "DateTime": "DATE_",
            "URL": "URL_",
            "Passport": "PASSPORT_",
            "DriverLicense": "DRIVER_LICENSE_",
            "InternationalBankingAccountNumber": "BANK_ACCOUNT_",
            "EUSocialSecurityNumber": "SSN_",
            "FRSocialSecurityNumber": "SSN_",
            "ESSocialSecurityNumber": "SSN_",
            "CHSocialSecurityNumber": "SSN_",
            "USSocialSecurityNumber": "SSN_",
            # Add more mappings as needed
        }
        mapped_category = custom_category_map.get(category, category)
        # Normalize value for comparison (case-insensitive, strip whitespace)
        normalized_value = value.lower().strip()

        # Initialize category tracking if needed
        if mapped_category not in self._pii_value_map:
            self._pii_value_map[mapped_category] = {}
            self._pii_counters[mapped_category] = 1
        
        # Check if we've seen this value before
        if normalized_value in self._pii_value_map[mapped_category]:
            # Reuse existing ID
            seq_id = self._pii_value_map[mapped_category][normalized_value]
        else:
            # Assign new sequential ID
            seq_id = self._pii_counters[mapped_category]
            self._pii_value_map[mapped_category][normalized_value] = seq_id
            self._pii_counters[mapped_category] += 1
        
        import random
        import string
        ambiguous_letters = set('0oO8bB')
        code = None
        if mapped_category == "NAME_":
            allowed_letters = [c for c in string.ascii_uppercase if c not in ambiguous_letters]
            # Ensure no repeated letters
            if len(allowed_letters) >= 5:
                code = ''.join(random.sample(allowed_letters, 5))
            else:
                code = ''.join(random.choices(allowed_letters, k=5))
        elif mapped_category == "PHONE_":
            allowed_digits = [c for c in string.digits if c not in ambiguous_letters]
            # Ensure no repeated digits
            if len(allowed_digits) >= 5:
                code = ''.join(random.sample(allowed_digits, 5))
            else:
                code = ''.join(random.choices(allowed_digits, k=5))
        elif mapped_category == "SSN_":
            allowed_digits = [c for c in string.digits if c not in ambiguous_letters]
            # Ensure no repeated digits
            if len(allowed_digits) >= 5:
                code = ''.join(random.sample(allowed_digits, 5))
            else:
                code = ''.join(random.choices(allowed_digits, k=5))        
        else:
            import uuid
            code = uuid.uuid4().hex[:4].upper()
        if mapped_category in ["NAME_"]:
            if len(value) >= 13:
                return f"{mapped_category.upper()}_{code}"
            else:
                return f"{code}"
        elif mapped_category in ["SSN_"]:    
            if len(value) >= 10:
                return f"{mapped_category.upper()}_{code}"
            else:
                return f"{code}"
        elif mapped_category in ["PHONE_"]:
                return f"{mapped_category.upper()}_{code}"   
        else:
            return f"{mapped_category.upper()}_{code}"
    def _map_azure_category(self, category: str) -> PIICategory:
        """
        Map Azure PII category string to PIICategory enum.
        (Same mapping as AzureRedactionService)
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
        (Same interface as AzureRedactionService)
        """
        if not texts:
            return []

        semaphore = asyncio.Semaphore(max_concurrent)

        async def redact_with_semaphore(text: str) -> RedactionResult:
            async with semaphore:
                return await self.redact_async(text, language, store_tokens, min_confidence)

        results = await asyncio.gather(
            *[redact_with_semaphore(text) for text in texts],
            return_exceptions=False,
        )

        return results

    def get_token_map(self) -> Dict[str, str]:
        """Get mapping of token IDs to original values."""
        return {
            token_id: token.original_value 
            for token_id, token in self._token_store.items()
        }

    def clear_token_store(self) -> None:
        """Clear the stored tokens."""
        self._token_store.clear()

    async def close(self) -> None:
        """Close HTTP client and release connections."""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None

    async def __aenter__(self) -> "GatewayRedactionService":
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.close()
