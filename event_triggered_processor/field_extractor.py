"""
Field Extraction Orchestrator.

Orchestrates the complete document processing pipeline:
1. Document text extraction
2. PII redaction
3. Field extraction with LLM
4. Response unredaction
5. Result formatting

This is the main service that ties everything together.
"""

import json
import time
from typing import Dict, Any, List, Optional
from datetime import datetime

from services.document_extractor import DocumentExtractor
from services.redaction_service import AzureRedactionService
from services.gateway_redaction_service import GatewayRedactionService
from services.llm_service import LLMService
from services.config import AzureConfig
from models.input_schema import FieldDefinition
from models.output_schema import (
    ExtractionResponse
)
from prompts import EXTRACTION_PROMPT_TEMPLATE

from aws_lambda_powertools import Logger
logger = Logger(service="event-processor-v3-langgraph")


class FieldExtractor:
    """
    Field extraction orchestrator.
    
    Coordinates the full pipeline:
    1. Extract text from document
    2. Redact PII
    3. Extract fields using LLM
    4. Unmask redacted values
    5. Format result
    
    Example:
        config = AzureConfig.from_secrets_manager("olympus-secrets")
        extractor = FieldExtractor(config)
          result = await extractor.process_document(
            file_bytes=pdf_bytes,
            filename="contract.pdf",
            field_list=[...],
            language_code="fr"
        )
    """
    
    def __init__(
        self,
        config: AzureConfig,
        use_redaction: bool = True,
        use_textract: bool = True
    ):
        """
        Initialize field extractor.
        
        Args:
            config: Azure configuration
            use_redaction: Whether to use PII redaction
            use_textract: Whether to use AWS Textract for OCR
        """
        self.config = config
        self.use_redaction = use_redaction
        
        # Initialize services
        self.document_extractor = DocumentExtractor(use_textract=use_textract)
          # Choose redaction service based on configuration
        if use_redaction:
            if config.use_gateway:
                logger.info("Initializing Gateway-based redaction service")
                self.redaction_service = GatewayRedactionService(config)
            else:
                logger.info("Initializing Azure SDK-based redaction service")
                self.redaction_service = AzureRedactionService(config)
        else:
            self.redaction_service = None
        
        self.llm_service = LLMService(config)
    
    async def process_document(
        self,
        file_bytes: bytes,
        filename: str,
        field_list: List[FieldDefinition],
        language_code: str = "en",
        document_id: Optional[str] = None
    ) -> ExtractionResponse:
        """
        Process a single document and extract fields.
        
        Args:
            file_bytes: Document file bytes
            filename: Original filename
            field_list: List of fields to extract
            language_code: Language code (e.g., 'fr', 'en')
            document_id: Document identifier
        
        Returns:
            ProcessingResponse with extracted fields or error
        """
        start_time = time.time()
        started_at = datetime.utcnow().isoformat() + 'Z'
        doc_id = document_id or filename
        
        try:
            # Step 1: Extract text from document
            logger.info(f"Extracting text from {filename}")
            extraction_result = await self.document_extractor.extract_from_bytes(
                file_bytes, filename
            )
            
            if not extraction_result.get("success"):
                raise ValueError(f"Text extraction failed: {extraction_result.get('error')}")
            
            extracted_text = extraction_result["extracted_text"]
            
            if not extracted_text or len(extracted_text.strip()) < 10:
                raise ValueError("No meaningful text could be extracted from document")
            
            logger.info(f"Extracted {len(extracted_text)} characters from {filename}")
              # Step 2: Redact PII (if enabled)
            redaction_result = None
            entities_redacted = 0
            redaction_categories = []
            
            if self.use_redaction and self.redaction_service:
                logger.info(f"Redacting PII from {filename}")
                redaction_result = await self.redaction_service.redact_async(
                    text=extracted_text,
                    language=language_code,
                    store_tokens=True
                )
                
                entities_redacted = len(redaction_result.tokens)
                redaction_categories = list(set(
                    token.category.value for token in redaction_result.tokens
                ))
                
                # Log redaction completion with detailed stats
                logger.info(
                    f"✅ Redaction complete for {filename} | "
                    f"Original length: {len(extracted_text)} chars | "
                    f"Redacted length: {len(redaction_result.redacted_text)} chars | "
                    f"PII entities found: {entities_redacted} | "
                    f"Categories: {', '.join(redaction_categories) if redaction_categories else 'None'}"
                )
                
                text_for_llm = redaction_result.redacted_text
            else:
                text_for_llm = extracted_text
              # Step 3: Extract fields using LLM
            logger.info(f"Extracting {len(field_list)} fields from {filename}")
            llm_response = await self._extract_fields_with_llm(
                text=text_for_llm,
                field_list=field_list,
                language_code=language_code,
                document_id=doc_id
            )
            
            # Step 4: Unmask redacted values in fieldValuesList
            if redaction_result:
                logger.info(f"Unmasking redacted values in {filename}")
                llm_response = self._unmask_field_values_list(llm_response, redaction_result)
              # Step 5: Format result as ExtractionResponse
            processing_time = (time.time() - start_time) * 1000  # milliseconds
            
            extraction_response = ExtractionResponse(
                messageTypeVersion="1.0",
                requestIdentifier="",
                status="success",
                fieldValuesList=llm_response["fieldValuesList"]
            )
            
            logger.info(f"Document processing completed successfully for {filename}")
            
            # Return the new format
            return extraction_response
        
        except Exception as e:
            logger.error(f"Processing failed for {filename}: {str(e)}", exc_info=True)
            
            # Return error in new format
            return ExtractionResponse(
                messageTypeVersion="1.0",
                requestIdentifier="",
                status="failed",
                fieldValuesList=[]
            )
    
    async def _extract_fields_with_llm(
        self,
        text: str,
        field_list: List[FieldDefinition],
        language_code: str,
        document_id: str = "doc1"
    ) -> Dict[str, Any]:
        """
        Extract fields from text using Azure OpenAI.
        
        Returns the new structured format with fieldValuesList.
        
        Args:
            text: Text to extract from (redacted or unredacted)
            field_list: List of field definitions
            language_code: Language code
            document_id: Document identifier for the response
        
        Returns:
            Dictionary with fieldValuesList structure
        """
        # Build field instructions for the prompt
        field_instructions = self._build_field_instructions(field_list)
        fields_list = ", ".join([f'"{field.fieldKey}"' for field in field_list])
        
        # Truncate text if too long (keep first 15000 chars to stay within token limits)
        if len(text) > 15000:
            text = text[:15000] + "\n\n[... text truncated ...]"
        
        # Format the prompt using the template
        user_prompt = EXTRACTION_PROMPT_TEMPLATE.format(
            language_code=language_code,
            num_documents=1,
            fields_list=fields_list,
            field_instructions=field_instructions
        )
        
        # Add document text to prompt
        user_prompt += f"\n\nDocument text:\n---\n{text}\n---"
        
        # System prompt
        system_prompt = f"""You are an expert document analyzer specializing in extracting structured information from documents.
Your task is to analyze the document and extract the specified fields with high accuracy.
Always return valid JSON in the exact format requested."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        response = await self.llm_service.chat_completion(
            messages=messages,
            # temperature=0.0,
            model="gpt-4.1-mini_2025-04-14-pgo-emea"
        )
        
        # Parse JSON response
        try:
            llm_response = json.loads(response["content"])
            
            # Validate response has fieldValuesList
            if "fieldValuesList" not in llm_response:
                logger.error(f"LLM response missing fieldValuesList. Response: {llm_response}")
                raise ValueError("LLM response missing fieldValuesList")
            
            # Ensure all fields have required structure
            for field_item in llm_response["fieldValuesList"]:
                if "fieldKey" not in field_item or "fieldValues" not in field_item:
                    raise ValueError(f"Invalid field item structure: {field_item}")
                
                # Ensure fieldValues is a list
                if not isinstance(field_item["fieldValues"], list):
                    field_item["fieldValues"] = [field_item["fieldValues"]]
                
                # Validate each field value has required fields
                for field_value in field_item["fieldValues"]:
                    # Ensure required fields exist
                    field_value.setdefault("documentId", document_id)
                    field_value.setdefault("retrievedValue", "NA")
                    field_value.setdefault("confidenceScore", "")
                    field_value.setdefault("pageNumber", "")
                    field_value.setdefault("sectionName", "")
            
            # Ensure ALL requested fields are present in response (add missing fields with NA)
            llm_response = self._ensure_all_fields_present(llm_response, field_list, document_id)
            
            return llm_response
        
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {e}")
            logger.error(f"Response content: {response['content']}")
            raise ValueError(f"LLM returned invalid JSON: {str(e)}")
    
    def _unmask_field_values_list(
        self,
        llm_response: Dict[str, Any],
        redaction_result
    ) -> Dict[str, Any]:
        """
        Unmask redacted values in the fieldValuesList structure.
          Args:
            llm_response: LLM response with fieldValuesList
            redaction_result: RedactionResult with tokens
        
        Returns:
            Updated llm_response with unmasked values
        """
        if "fieldValuesList" not in llm_response:
            return llm_response
        
        for field_item in llm_response["fieldValuesList"]:
            if "fieldValues" in field_item:
                for field_value in field_item["fieldValues"]:
                    if "retrievedValue" in field_value:
                        # Unmask the value by replacing all redaction tokens
                        unmasked_value = field_value["retrievedValue"]
                        for token in redaction_result.tokens:
                            unmasked_value = unmasked_value.replace(token.token_id, token.original_value)
                        field_value["retrievedValue"] = unmasked_value
        
        return llm_response
    
    def _ensure_all_fields_present(
        self,
        llm_response: Dict[str, Any],
        field_list: List[FieldDefinition],
        document_id: str
    ) -> Dict[str, Any]:
        """
        Ensure all requested fields are present in the response.
        
        If a field is missing from the LLM response, add it with "NA" value.
        
        Args:
            llm_response: LLM response with fieldValuesList
            field_list: Original list of requested fields
            document_id: Document identifier
        
        Returns:
            Updated llm_response with all fields present
        """
        if "fieldValuesList" not in llm_response:
            llm_response["fieldValuesList"] = []
        
        # Get list of field keys already in response
        existing_field_keys = {
            item["fieldKey"] for item in llm_response["fieldValuesList"]
            if "fieldKey" in item
        }
        
        # Add missing fields with NA value
        for field in field_list:
            if field.fieldKey not in existing_field_keys:
                logger.info(f"Field '{field.fieldKey}' not found in LLM response, adding with NA")
                llm_response["fieldValuesList"].append({
                    "fieldKey": field.fieldKey,
                    "fieldValues": [
                        {
                            "documentId": document_id,
                            "retrievedValue": "NA",
                            "confidenceScore": "",
                            "pageNumber": "",
                            "sectionName": ""
                        }
                    ]
                })
        
        return llm_response
    
    def _build_field_instructions(self, field_list: List[FieldDefinition]) -> str:
        """
        Build field-specific instructions for the prompt.
        
        Args:
            field_list: List of field definitions
        
        Returns:
            Formatted field instructions string
        """
        instructions = []
        
        for field in field_list:
            instruction = f"**{field.fieldKey}** ({field.fieldType})"
            
            if field.fieldHelpText:
                instruction += f"\n  - Help: {field.fieldHelpText}"
            
            if field.additionalPrompt:
                instruction += f"\n  - Instructions: {field.additionalPrompt}"
            
            if field.additionalContext:
                instruction += f"\n  - Context: {field.additionalContext}"
            
            instructions.append(instruction)
        
        return "\n\n".join(instructions)
    
    async def close(self):
        """Close all service connections."""
        if self.redaction_service:
            await self.redaction_service.close()
        if self.llm_service:
            await self.llm_service.aclose()
    
    async def __aenter__(self):
        """Async context manager entry."""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()
