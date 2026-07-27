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
import re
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
    "Address",
    "InternationalBankingAccountNumber",
    # "IPAddress",
    "DateTime",
    "Date",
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
    "CreditCardNumber",
    "PassportNumber",
    "DriversLicenseNumber",
    "UKNationalInsuranceNumber"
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

    def _combine_page_texts(self, page_texts: List[str]) -> Dict[str, Any]:
        """Combine page texts into a single string and return absolute offsets per page."""
        full_text_parts = []
        page_base_offsets = []
        cursor = 0

        for idx, page_text in enumerate(page_texts):
            safe_text = page_text or ""
            page_base_offsets.append(cursor)
            full_text_parts.append(safe_text)
            cursor += len(safe_text)
            if idx < len(page_texts) - 1:
                full_text_parts.append("\n")
                cursor += 1

        return {
            "full_text": "".join(full_text_parts),
            "page_base_offsets": page_base_offsets,
        }

    def _augment_entities_with_form_rules(
        self,
        text: str,
        entities: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Add high-value, form-aware fallback entities when gateway misses structured fields.
        """
        logger.info("=== _augment_entities_with_form_rules RUNNING ===", extra={
            "text_length": len(text) if text else 0,
            "existing_entity_count": len(entities),
            "text_preview": (text or "")[:300],
        })

        if not text:
            return entities

        augmented = list(entities)
        seen = {
            ((e.get("text") or "").lower().strip(), e.get("offset"), e.get("length"), (e.get("category") or "").upper())
            for e in augmented
        }

        def add_entity(value: str, category: str, offset: int, confidence: float = 0.99) -> None:
            clean = (value or "").strip()
            if not clean:
                return
            key = (clean.lower(), offset, len(clean), category.upper())
            if key in seen:
                return
            seen.add(key)
            augmented.append({
                "text": clean,
                "category": category,
                "subcategory": "rule_based_fallback",
                "confidence_score": confidence,
                "offset": offset,
                "length": len(clean),
            })

        # Date of birth — wide-window scan after the label.
        # Azure DI may place non-whitespace OCR artefacts between the label and value,
        # so a fixed \s{0,N} gap fails.  Scan 200 chars after the label instead.
        for label_m in re.finditer(r"(?i)(?:date\s+of\s+birth|dob)", text):
            window_start = label_m.end()
            window = text[window_start:window_start + 200]
            dob_m = re.search(r"((?:\d{1,2}\s+){2}\d{2,4})", window)
            if dob_m:
                value = dob_m.group(1).strip()
                offset = window_start + dob_m.start(1)
                add_entity(value, "DateTime", offset)

        # UK National Insurance — wide-window scan after the label.
        # Azure DI OCR of HMRC forms puts arbitrary content (section numbers, box
        # outlines, and interleaved address lines from the second column) between
        # the label line and the handwritten value.  Use a 500-char window so that
        # even deeply-displaced values are caught.
        # Regex handles both spaced "81 43 54 0" and compact "8143540" digit-runs.
        _NI_VALUE_RE = re.compile(
            r"([A-Z]{1,2}\s*\d{1,2}\s*\d{1,2}\s*\d{1,2}\s*\d?\s*[A-Z0-9])",
            re.IGNORECASE,
        )
        for label_m in re.finditer(r"(?i)national\s+insurance\s+number", text):
            window_start = label_m.end()
            window = text[window_start:window_start + 500]
            ni_m = _NI_VALUE_RE.search(window)
            if ni_m:
                value = ni_m.group(1).strip()
                offset = window_start + ni_m.start(1)
                add_entity(value, "UKNationalInsuranceNumber", offset)

        # Failsafe: direct NI-pattern scan with no label dependency.
        # Catches cases where the label is absent, OCR mangled it, or the value
        # appears far outside the label window.
        # Standard UK NI format: XX 99 99 99 X  (2 letters, 6 digits, 1 alphanumeric).
        # Negative lookaround prevents matching inside longer alphanumeric strings.
        for ni_m in re.finditer(
            r"(?<![A-Z0-9])([A-Z]{2}\s*\d{2}\s*\d{2}\s*\d{2}\s*[A-Z0-9])(?![A-Z0-9])",
            text,
            re.IGNORECASE,
        ):
            value = ni_m.group(1).strip()
            offset = ni_m.start(1)
            add_entity(value, "UKNationalInsuranceNumber", offset)

        # First name(s) field value.
        # Multi-column OCR (Azure DI reads lines in vertical order) can displace the
        # handwritten name value many lines away from the "First names" label — e.g.
        # "Country\nRuby\nUSA" when the name sits at the same vertical position as the
        # address column.  Scan a wide window (1000 chars) after the label and look for
        # the first line that contains ONLY a short capitalised name.
        _first_name_skip = re.compile(
            r"(?i)\b(do|not|enter|initials|shortened|example|jim|james|liz|elizabeth"
            r"|last|name|home|address|national|insurance|date|birth|male|female"
            r"|country|postcode|employment|start|employer|student|loan|payment"
            r"|checklist|employer|information|circumstances|revenue|customs)\b"
        )
        for label_match in re.finditer(r"(?i)first\s+names?", text):
            window_start = label_match.end()
            window = text[window_start:window_start + 1000]
            name_match = re.search(
                r"(?m)^([A-Z][a-z]{1,24}(?:\s+[A-Z][a-z]{1,24}){0,2})\s*$",
                window,
            )
            if not name_match:
                continue
            value = name_match.group(1).strip()
            if _first_name_skip.search(value):
                continue
            offset = window_start + name_match.start(1)
            add_entity(value, "Person", offset)

        # Address block lines under Home address label (up to three lines)
        for match in re.finditer(
            r"(?is)(?:home\s+address)\s*(?:[:\-])?\s*(?:\n\s*)"
            r"([^\n]{3,120})(?:\n\s*([^\n]{2,120}))?(?:\n\s*([^\n]{2,120}))?",
            text,
        ):
            for group_index in (1, 2, 3):
                value = match.group(group_index)
                if not value:
                    continue
                clean = value.strip()
                if not clean:
                    continue
                if re.search(r"\b(national\s+insurance|employment\s+start\s+date|date\s+of\s+birth)\b", clean, re.IGNORECASE):
                    continue
                offset = text.find(clean, match.start(), match.end())
                if offset >= 0:
                    add_entity(clean, "Address", offset)

        added = augmented[len(entities):]
        logger.info("=== _augment_entities_with_form_rules DONE ===", extra={
            "entities_added": len(added),
            "added_values": [(e["text"], e["category"]) for e in added],
            "total_entities": len(augmented),
        })

        return augmented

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

            logger.info(f"GatewayRedactionService Response Print (internal gateway)", extra={"response": result})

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
                                # Keep phone redaction permissive enough for country formats.
                                if entity["category"] == "PhoneNumber":
                                    phone_digits = re.sub(r"\D", "", entity["text"])
                                    if len(phone_digits) < 7:
                                        continue
                                    # If the gateway labelled a digit-run as PhoneNumber but the
                                    # characters immediately before it in the raw text are NI-style
                                    # letters (e.g. "CF "), reclassify the entity as
                                    # UKNationalInsuranceNumber and expand its span to include those
                                    # letters.  This corrects the common misclassification of
                                    # "CF 81 43 54 0" where the gateway only sees "81 43 54 0".
                                    phone_offset = entity["offset"]
                                    prefix_start = max(0, phone_offset - 4)
                                    prefix_text = text[prefix_start:phone_offset]
                                    prefix_m = re.search(r"([A-Z]{1,2}\s*)$", prefix_text, re.IGNORECASE)
                                    if prefix_m:
                                        prefix = prefix_m.group(1)
                                        new_text = prefix + entity["text"]
                                        new_offset = phone_offset - len(prefix)
                                        logger.info(
                                            "Reclassifying PhoneNumber as UKNationalInsuranceNumber "
                                            f"after detecting NI prefix: {new_text!r}",
                                            extra={"original_text": entity["text"], "new_text": new_text}
                                        )
                                        entities.append({
                                            "text": new_text,
                                            "category": "UKNationalInsuranceNumber",
                                            "subcategory": "reclassified_from_phone",
                                            "confidence_score": entity["confidenceScore"],
                                            "offset": new_offset,
                                            "length": len(new_text),
                                        })
                                        continue  # skip adding original phone entity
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
            
            return self._augment_entities_with_form_rules(text, entities)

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
            combined = self._combine_page_texts(text)
            page_base_offsets = combined["page_base_offsets"]
            full_text_string = combined["full_text"]

            entities = []
            for page_index, page_entities in enumerate(all_page_entities):
                page_offset = page_base_offsets[page_index]
                for entity in page_entities:
                    adjusted = entity.copy()
                    adjusted["offset"] = int(entity.get("offset", 0)) + page_offset
                    entities.append(adjusted)

            entities = self._augment_entities_with_form_rules(full_text_string, entities)
            print(f"here is the list of unique entities detected across all pages: {[e['text'] for e in entities]}")
        else:
            full_text_string = text
            entities = await self.detect_pii(text, language)
            entities = self._augment_entities_with_form_rules(full_text_string, entities)

        # Filter by confidence
        if min_confidence > 0:
            entities = [e for e in entities if e["confidence_score"] >= min_confidence]
            print(f"after filtering by confidence > {min_confidence}, entities: {[e['text'] for e in entities]}")

        # Filter out non-numeric DateTime/Date entities (ordinal false positives like "first", "next 3")
        entities = [
            e for e in entities
            if e.get("category", "") not in ("DateTime", "Date")
            or bool(re.search(r'\d', e.get("text", "") or ""))
        ]

        logger.info("Final redaction entities after filtering", extra={
            "entity_count": len(entities),
            "entities": entities,
            "min_confidence": min_confidence,
            "input_mode": "page_list" if isinstance(text, list) else "single_text"
        })

        # Redact locally based on API detection
        result = self._redact_with_entities(full_text_string, entities)

        logger.info("Final redacted text output", extra={
            "redacted_text": result.redacted_text,
            "redacted_text_length": len(result.redacted_text),
            "token_count": len(result.tokens)
        })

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

        # Filter out non-numeric DateTime/Date entities (ordinal false positives like "first", "next 3")
        entities = [
            e for e in entities
            if e.get("category", "") not in ("DateTime", "Date")
            or bool(re.search(r'\d', e.get("text", "") or ""))
        ]

        # Add rule-based fallback entities for form fields the gateway may have missed
        entities = self._augment_entities_with_form_rules(text, entities)

        logger.info("Final redaction entities after filtering", extra={
            "entity_count": len(entities),
            "entities": entities,
            "min_confidence": min_confidence,
            "input_mode": "single_text"
        })

        # Redact locally based on API detection
        result = self._redact_with_entities(text, entities)

        logger.info("Final redacted text output", extra={
            "redacted_text": result.redacted_text,
            "redacted_text_length": len(result.redacted_text),
            "token_count": len(result.tokens)
        })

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

        # Resolve category per value while preserving all offsets.
        # If categories conflict for same value, prefer non-CUSTOM.
        value_category_map = {}
        for entity in entities:
            norm_value = (entity.get("text") or "").lower().strip()
            if not norm_value:
                continue
            cat_upper = (entity.get("category") or "").upper()

            if norm_value not in value_category_map:
                value_category_map[norm_value] = entity.get("category")
            else:
                prev_cat_upper = (value_category_map[norm_value] or "").upper()
                prev_is_custom = prev_cat_upper == "CUSTOM"
                curr_is_custom = cat_upper == "CUSTOM"

                if prev_is_custom and not curr_is_custom:
                    value_category_map[norm_value] = entity.get("category")

        # Remove exact duplicate spans but keep repeated values at different offsets.
        deduped_entities = []
        seen_spans = set()
        for entity in entities:
            norm_value = (entity.get("text") or "").lower().strip()
            offset = int(entity.get("offset", 0))
            length = int(entity.get("length", 0))
            if not norm_value or length <= 0:
                continue
            span_key = (norm_value, offset, length)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)

            adjusted = entity.copy()
            adjusted["category"] = value_category_map.get(norm_value, entity.get("category"))
            deduped_entities.append(adjusted)

        # Remove entities whose span is fully contained within a larger entity's span.
        # This prevents the gateway's partial match (e.g. "81 43 54 0" as PhoneNumber)
        # from clobbering a rule-based full match (e.g. "CF 81 43 54 0" as NI number).
        def _is_contained(inner, outer) -> bool:
            i_start = int(inner.get("offset", 0))
            i_end = i_start + int(inner.get("length", 0))
            o_start = int(outer.get("offset", 0))
            o_end = o_start + int(outer.get("length", 0))
            return o_start <= i_start and i_end <= o_end and (i_start, i_end) != (o_start, o_end)

        non_contained = []
        for i, entity in enumerate(deduped_entities):
            contained = any(
                _is_contained(entity, other)
                for j, other in enumerate(deduped_entities)
                if i != j
            )
            if not contained:
                non_contained.append(entity)

        sorted_entities = sorted(non_contained, key=lambda e: e["offset"], reverse=True)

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
            "DateTime": "DATE_",
            "Date": "DATE_",
            "URL": "URL_",
            "Passport": "PASSPORT_",
            "PassportNumber": "PASSPORT_",
            "USUKPassportNumber": "PASSPORT_",
            "DriverLicense": "DRIVER_LICENSE_",
            "DriversLicenseNumber": "DRIVER_LICENSE_",
            "UKDriversLicenseNumber": "DRIVER_LICENSE_",
            "InternationalBankingAccountNumber": "BANK_ACCOUNT_",
            "USBankAccountNumber": "BANK_ACCOUNT_",
            "EUSocialSecurityNumber": "SSN_",
            "FRSocialSecurityNumber": "SSN_",
            "ESSocialSecurityNumber": "SSN_",
            "CHSocialSecurityNumber": "SSN_",
            "UKNationalInsuranceNumber": "NI_",
            "UKNationalHealthNumber": "NHN_",
            "INPermanentAccount": "PAN_",
            "INUniqueIdentificationNumber": "UID_",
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
        import uuid as _uuid_mod
        ambiguous_letters = set('0oO8bB')
        code = None
        if mapped_category == "NAME_":
            allowed_letters = [c for c in string.ascii_uppercase if c not in ambiguous_letters]
            if len(allowed_letters) >= 5:
                code = ''.join(random.sample(allowed_letters, 5))
            else:
                code = ''.join(random.choices(allowed_letters, k=5))
        elif mapped_category in ("PHONE_", "SSN_", "NI_", "NHN_"):
            allowed_digits = [c for c in string.digits if c not in ambiguous_letters]
            if len(allowed_digits) >= 5:
                code = ''.join(random.sample(allowed_digits, 5))
            else:
                code = ''.join(random.choices(allowed_digits, k=5))
        elif mapped_category == "DATE_":
            allowed_digits = [c for c in string.digits if c not in ambiguous_letters]
            if len(allowed_digits) >= 6:
                code = ''.join(random.sample(allowed_digits, 6))
            else:
                code = ''.join(random.choices(allowed_digits, k=6))
        else:
            code = _uuid_mod.uuid4().hex[:4].upper()
        if mapped_category in ["NAME_"]:
            if len(value) >= 13:
                return f"{mapped_category.upper()}_{code}"
            else:
                return f"{code}"
        elif mapped_category in ["SSN_", "PHONE_", "NI_", "NHN_"]:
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
            "CreditCardNumber": PIICategory.CREDIT_CARD,
            "IPAddress": PIICategory.IP_ADDRESS,
            "Person": PIICategory.PERSON,
            "Organization": PIICategory.ORGANIZATION,
            "Address": PIICategory.ADDRESS,
            "USSocialSecurityNumber": PIICategory.SSN,
            "EUSocialSecurityNumber": PIICategory.SSN,
            "FRSocialSecurityNumber": PIICategory.SSN,
            "ESSocialSecurityNumber": PIICategory.SSN,
            "CHSocialSecurityNumber": PIICategory.SSN,
            "UKNationalInsuranceNumber": PIICategory.SSN,
            "SSN": PIICategory.SSN,
            "Date": PIICategory.DATE,
            "DateTime": PIICategory.DATE,
            "URL": PIICategory.URL,
            "Passport": PIICategory.PASSPORT,
            "USUKPassportNumber": PIICategory.PASSPORT,
            "PassportNumber": PIICategory.PASSPORT,
            "DriverLicense": PIICategory.DRIVER_LICENSE,
            "DriversLicenseNumber": PIICategory.DRIVER_LICENSE,
            "UKDriversLicenseNumber": PIICategory.DRIVER_LICENSE,
            "BankAccount": PIICategory.BANK_ACCOUNT,
            "USBankAccountNumber": PIICategory.BANK_ACCOUNT,
            "InternationalBankingAccountNumber": PIICategory.BANK_ACCOUNT,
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