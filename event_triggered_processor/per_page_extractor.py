import os
import json
import re
import tempfile
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional
import logging

# Import the improved image processing functions
from services.image_processing import extract_page_images, extract_data_with_llm
from prompts.prompt_builder import build_extraction_prompt

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global prompt cache to avoid regenerating same prompts
_prompt_cache = {}

def clean_and_parse_llm_response(raw_response: str, page_num: int, file_name: str) -> tuple:
    """
    Enhanced LLM response cleaning and parsing with detailed error tracking
    
    Returns:
        tuple: (parsed_result, success, error_details)
    """
    try:
        # Handle None or empty response
        if raw_response is None:
            error_msg = f"LLM returned None response for page {page_num}"
            print(f"         {error_msg}")
            return {"error": error_msg}, False, error_msg
        
        if not isinstance(raw_response, str):
            raw_response = str(raw_response)
        
        print(f"         CLEANING LLM RESPONSE FOR PAGE {page_num}")
        print(f"         Raw response length: {len(raw_response)} characters")
        print(f"         Raw response preview: {repr(raw_response[:200])}")
        
        # Step 1: Basic cleaning
        cleaned = raw_response.strip()
        
        # Step 2: Remove common LLM prefixes/suffixes
        prefixes_to_remove = [
            "Here is the extracted data:",
            "Here's the extracted information:",
            "The extracted fields are:",
            "Based on the image analysis:",
            "Here is the JSON:",
            "```json",
            "```",
            "JSON:",
            "Result:"
        ]
        
        for prefix in prefixes_to_remove:
            if cleaned.lower().startswith(prefix.lower()):
                cleaned = cleaned[len(prefix):].strip()
                print(f"         Removed prefix: '{prefix}'")
        
        # Remove trailing explanations
        suffixes_to_remove = [
            "```",
            "\n\nNote:",
            "\n\nExplanation:",
            "\n\nThis JSON contains"
        ]
        
        for suffix in suffixes_to_remove:
            if suffix.lower() in cleaned.lower():
                cleaned = cleaned.split(suffix)[0].strip()
                print(f"         Removed suffix: '{suffix}'")
        
        print(f"         Cleaned response: {repr(cleaned[:200])}")
        
        # Step 3: Try direct JSON parsing
        try:
            parsed = json.loads(cleaned)
            print(f"         Direct JSON parsing successful")
            return parsed, True, None
        except json.JSONDecodeError as e:
            print(f"         Direct JSON parsing failed: {str(e)}")
            print(f"         Error position: {e.pos if hasattr(e, 'pos') else 'unknown'}")
        
        # Step 4: Try to extract JSON from text using regex
        print(f"         Attempting regex JSON extraction...")
        json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        json_matches = re.findall(json_pattern, cleaned, re.DOTALL)
        
        if json_matches:
            print(f"         Found {len(json_matches)} potential JSON objects")
            for i, match in enumerate(json_matches):
                try:
                    parsed = json.loads(match)
                    print(f"         Regex extraction successful (match {i+1})")
                    return parsed, True, None
                except json.JSONDecodeError as e:
                    print(f"         Regex match {i+1} failed: {str(e)}")
                    continue
        
        # Step 5: Try to fix common JSON issues
        print(f"         Attempting to fix common JSON issues...")
        
        # Fix single quotes to double quotes
        fixed_quotes = cleaned.replace("'", '"')
        try:
            parsed = json.loads(fixed_quotes)
            print(f"         Quote fixing successful")
            return parsed, True, None
        except json.JSONDecodeError:
            print(f"         Quote fixing failed")
        
        # Fix trailing commas
        fixed_commas = re.sub(r',(\s*[}\]])', r'\1', fixed_quotes)
        try:
            parsed = json.loads(fixed_commas)
            print(f"         Comma fixing successful")
            return parsed, True, None
        except json.JSONDecodeError:
            print(f"         Comma fixing failed")
        
        # Step 6: Manual key-value extraction as last resort
        print(f"         All JSON parsing failed, attempting manual extraction...")
        manual_result = extract_key_values_manually(cleaned)
        if manual_result:
            print(f"         Manual extraction successful: {manual_result}")
            return manual_result, False, "Used manual extraction fallback"
        
        # Step 7: Complete failure
        error_details = f"Complete parsing failure for page {page_num} of {file_name}"
        print(f"         {error_details}")
        print(f"         Failed response: {repr(cleaned)}")
        
        return {
            "parsing_error": "Could not parse LLM response",
            "raw_response": cleaned,
            "page": page_num,
            "file": file_name
        }, False, error_details
        
    except Exception as e:
        error_msg = f"Exception during response cleaning: {str(e)}"
        print(f"         {error_msg}")
        return {"error": error_msg}, False, error_msg


def extract_key_values_manually(text: str) -> Optional[Dict]:
    """
    Manual extraction of key-value pairs when JSON parsing fails
    """
    try:
        result = {}
        
        # Look for patterns like "key": "value" or key: value
        patterns = [
            r'"([^"]+)"\s*:\s*"([^"]*)"',  # "key": "value"
            r'"([^"]+)"\s*:\s*([^,}\n]+)',  # "key": value
            r'([A-Za-z_][A-Za-z0-9_]*)\s*:\s*"([^"]*)"',  # key: "value"
            r'([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^,}\n]+)'   # key: value
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for key, value in matches:
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if value.lower() in ['null', 'none', '']:
                    value = None
                result[key] = value
        
        return result if result else None
        
    except Exception as e:
        print(f"Manual extraction failed: {str(e)}")
        return None


def unredact_data(data, entity_maps: Dict[str, str]) -> any:
    """
    Recursively unredact data by replacing redacted tokens with original values
    
    Args:
        data: The data structure to unredact (dict, list, str, etc.)
        entity_maps: Dictionary mapping token_id to original values 
    
    Returns:
        Unredacted data structure
    """
    if not entity_maps:
        return data
    
    # entity_maps is already in the correct format: {token_id: original_value}
    # No need to reverse it
    
    def replace_in_data(item):
        if isinstance(item, dict):
            return {k: replace_in_data(v) for k, v in item.items()}
        elif isinstance(item, list):
            return [replace_in_data(element) for element in item]
        elif isinstance(item, str):
            # Replace redacted tokens with original values
            result = item
            for token_id, original_value in entity_maps.items():
                result = result.replace(token_id, original_value)
            return result
        else:
            return item
    
    return replace_in_data(data)


def create_page_extraction_prompt(fields_to_extract: List[str], page_num: int, file_name: str) -> str:
    """
    Create extraction prompt for individual page - fallback when prompt_builder doesn't work
    """
    fields_str = ", ".join(fields_to_extract)
    
    prompt = f"""
You are analyzing page {page_num} of document '{file_name}'.

Extract the following fields from this page image:
{fields_str}

Instructions:
1. Carefully analyze the image for the requested fields
2. Extract exact values as they appear in the document
3. If a field is not found on this page, return null
4. Return results in JSON format only
5. Be precise with field names and values

Return only a JSON object with the extracted fields:
{{
    "field_name": "extracted_value" or null
}}

Do not include any explanation or additional text outside the JSON.
"""
    return prompt


async def process_page_async(page_info: Dict, pdf_file: str, fields_to_extract: List[str],
                           grid_list: Optional[List[Dict]],
                           semaphore: asyncio.Semaphore) -> Dict:
    """
    Process a single page asynchronously with semaphore control
    """
    async with semaphore:  # Limit concurrent processing
        try:
            # Validate page_info
            if not page_info or not isinstance(page_info, dict):
                error_msg = f"Invalid page_info for {pdf_file}"
                print(f"         {error_msg}")
                return {
                    "file": pdf_file,
                    "page": 0,
                    "error": error_msg,
                    "llm_processing_successful": False,
                    "json_parsing_successful": False
                }
            
            page_num = page_info.get('page', 0)
            print(f"\n      PAGE {page_num} of {pdf_file} (ASYNC)")
            print(f"         Image path: {page_info.get('path', 'N/A')}")
            print(f"         Image size: {len(page_info.get('data', [])) if page_info.get('data') else 0} bytes")
            
            # Validate image data
            if not page_info.get('data'):
                error_msg = f"No image data for page {page_num} of {pdf_file}"
                print(f"         {error_msg}")
                return {
                    "file": pdf_file,
                    "page": page_num,
                    "error": error_msg,
                    "llm_processing_successful": False,
                    "json_parsing_successful": False
                }
            
            print(f"         Creating page-specific prompt (ASYNC)...")
            
            # Try to use existing prompt builder first, fallback to custom if it fails
            try:
                print(f"         Attempting to use build_extraction_prompt...")
                page_prompt = build_extraction_prompt(
                    fields_to_extract=fields_to_extract,
                    grid_list=grid_list,
                    content=f"Analyzing page {page_num} of document '{pdf_file}'"
                )
                print(f"         Used build_extraction_prompt successfully")
            except Exception as prompt_error:
                print(f"         build_extraction_prompt failed: {str(prompt_error)}")
                print(f"         Falling back to custom prompt creation...")
                page_prompt = create_page_extraction_prompt(fields_to_extract, page_num, pdf_file)
                print(f"         Used custom page extraction prompt")
            
            print(f"         Prompt length: {len(page_prompt)} characters")
            
            print(f"         Sending to LLM for extraction (ASYNC)...")
            # Run LLM call in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            llm_result = await loop.run_in_executor(
                None,  # Use default thread pool
                lambda: extract_data_with_llm(page_info['data'], page_prompt)
            )
            
            # Handle None result from LLM
            if llm_result is None:
                llm_result = "Error: LLM returned None result"
                print(f"         LLM returned None for page {page_num}")
            
            print(f"         LLM response received (ASYNC): {len(str(llm_result))} characters")
            print(f"         LLM result type: {type(llm_result)}")
            print(f"         LLM result from open AI: {llm_result}")
            # Enhanced parsing with detailed error tracking
            if isinstance(llm_result, str):
                parsed_llm_result, parsing_success, error_details = clean_and_parse_llm_response(
                    llm_result, page_num, pdf_file
                )
            elif isinstance(llm_result, dict):
                print(f"         LLM returned dict directly")
                parsed_llm_result = llm_result
                parsing_success = True
            else:
                print(f"         Unexpected LLM result type: {type(llm_result)}")
                parsed_llm_result = {"unexpected_type": str(llm_result)}
                parsing_success = False
            
            print(f"         Creating chunk data structure (ASYNC)...")
            # Create chunk in original format
            chunk = {
                "file": pdf_file,
                "page": page_num,
                "source_file": pdf_file,
                "image_path": page_info.get('path', ''),
                "extraction_method": "per_page_image_llm_async",
                "text": parsed_llm_result,
                "llm_result": parsed_llm_result,
                "llm_processing_successful": parsing_success and not (isinstance(parsed_llm_result, dict) and parsed_llm_result.get("error")),
                "json_parsing_successful": parsing_success
            }
            
            if chunk["llm_processing_successful"]:
                print(f"         Page {page_num} processed successfully (ASYNC)!")
            else:
                print(f"         Page {page_num} processed with issues (ASYNC)")
                
            print(f"         Success status: {chunk['llm_processing_successful']}")
            print(f"         JSON parsing: {chunk['json_parsing_successful']}")
            
            return chunk
            
        except Exception as page_error:
            print(f"         ASYNC ERROR processing page {page_num}: {str(page_error)}")
            
            # Create error chunk
            failed_chunk = {
                "file": pdf_file,
                "page": page_num,
                "source_file": pdf_file,
                "image_path": page_info.get('path', ''),
                "extraction_method": "per_page_image_llm_async",
                "text": {"error": str(page_error)},
                "llm_result": {"error": str(page_error)},
                "llm_processing_successful": False,
                "json_parsing_successful": False
            }
            print(f"         Error chunk created for page {page_num} (ASYNC)")
            return failed_chunk


def per_page_extractor(folder_path: str, document_type: str, 
                       fields_to_extract: List[str],
                       grid_list: Optional[List[Dict]] = None,
                       use_image_extraction: bool = True, max_concurrent: int = 3) -> Dict:
    """
    Extract data by sending each page image individually to LLM ASYNCHRONOUSLY - maintains original output format
    
    Args:
        folder_path: Path to folder containing PDF files
        document_type: Type of document (pdf_readable, pdf_scanned, etc.)
        extraction_service: Service to use for extraction
        fields_to_extract: List of fields to extract
        grid_list: List of grid/table configurations to extract
        output_format: Output format (json, excel, etc.)
        use_image_extraction: Whether to use image-based extraction (always True for this tool)
        max_concurrent: Maximum number of concurrent page processing (default 3)
    
    Returns:
        Dictionary containing all_chunks and entity_maps in original format
    """
    
    # Check if we're in an async context, if not, run in new event loop
    try:
        loop = asyncio.get_running_loop()
        # We're in an async context, need to use thread pool
        import concurrent.futures
        
        def run_async():
            return asyncio.run(per_page_extractor_async(
                folder_path, document_type,  
                fields_to_extract, grid_list, use_image_extraction, max_concurrent
            ))
        
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(run_async)
            return future.result()
            
    except RuntimeError:
        # No event loop running, use asyncio.run() directly
        return asyncio.run(per_page_extractor_async(
            folder_path, document_type, 
            fields_to_extract, grid_list, use_image_extraction, max_concurrent
        ))


async def per_page_extractor_async(folder_path: str, document_type: str, 
                                  fields_to_extract: List[str],
                                  grid_list: Optional[List[Dict]] = None,
                                  use_image_extraction: bool = True, max_concurrent: int = 3) -> Dict:
    """
    Async implementation of per-page extraction with concurrent processing
    """
    try:
        print("\n" + "="*60)
        print("STARTING ASYNC PER-PAGE EXTRACTION")
        print("="*60)
        print(f"Folder path: {folder_path}")
        print(f"Document type: {document_type}")
        print(f"Fields to extract: {fields_to_extract}")
        print(f"Use image extraction: {use_image_extraction}")
        print(f"Max concurrent pages: {max_concurrent}")
        
        logger.info(f"Starting async per-page extraction for folder: {folder_path}")
        logger.info(f"Fields to extract: {fields_to_extract}")
        logger.info(f"Max concurrent: {max_concurrent}")
        
        all_chunks = []
        entity_maps = {}
        processing_stats = {
            "files_processed": 0,
            "total_pages_processed": 0,
            "successful_pages": 0,
            "failed_pages": 0,
            "json_parsing_failures": 0,
            "manual_extraction_fallbacks": 0,
            "extraction_method": "per_page_image_llm_async",
            "dpi_used": 300,
            "max_concurrent": max_concurrent
        }
        
        # Get all PDF files in folder
        print("\nDISCOVERING PDF FILES...")
        print(f"   Scanning folder: {folder_path}")
        
        pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.pdf')]
        
        print(f"   Found {len(pdf_files)} PDF files:")
        for i, pdf_file in enumerate(pdf_files, 1):
            print(f"   {i}. {pdf_file}")
        
        if not pdf_files:
            print("   No PDF files found!")
            logger.warning("No PDF files found in the specified folder")
            return {
                "all_chunks": [],
                "entity_maps": {},
                "processing_stats": processing_stats
            }
        
        # Create semaphore for controlling concurrency
        semaphore = asyncio.Semaphore(max_concurrent)
        
        for pdf_file in pdf_files:
            pdf_path = os.path.join(folder_path, pdf_file)
            print(f"\nPROCESSING FILE: {pdf_file} (ASYNC)")
            print(f"   Full path: {pdf_path}")
            logger.info(f"Processing file: {pdf_file}")
            
            try:
                print(f"   Converting PDF to page images...")
                # Extract page images (reusing existing function)
                page_images_info = extract_page_images(pdf_path, dpi=300)
                
                if not page_images_info:
                    print(f"   No pages extracted from {pdf_file}")
                    logger.warning(f"No pages extracted from {pdf_file}")
                    continue
                
                print(f"   Extracted {len(page_images_info)} pages from {pdf_file}")
                print(f"   Starting concurrent processing of {len(page_images_info)} pages...")
                processing_stats["files_processed"] += 1
                
                # Create async tasks for all pages in this file
                page_tasks = []
                for page_info in page_images_info:
                    task = process_page_async(
                        page_info, pdf_file, fields_to_extract, 
                        grid_list, semaphore
                    )
                    page_tasks.append(task)
                
                # Process all pages concurrently
                print(f"   Processing {len(page_tasks)} pages concurrently (max {max_concurrent} at once)...")
                page_results = await asyncio.gather(*page_tasks, return_exceptions=True)
                
                # Collect results and update statistics
                for i, result in enumerate(page_results, 1):
                    processing_stats["total_pages_processed"] += 1
                    
                    if isinstance(result, Exception):
                        print(f"   Page task {i} failed with exception: {result}")
                        processing_stats["failed_pages"] += 1
                        # Create error chunk for failed task
                        error_chunk = {
                            "file": pdf_file,
                            "page": i,
                            "source_file": pdf_file,
                            "extraction_method": "per_page_image_llm_async",
                            "text": {"error": str(result)},
                            "llm_result": {"error": str(result)},
                            "llm_processing_successful": False,
                            "json_parsing_successful": False
                        }
                        all_chunks.append(error_chunk)
                    else:
                        all_chunks.append(result)
                        
                        # Update statistics based on result
                        if result.get("llm_processing_successful", False):
                            processing_stats["successful_pages"] += 1
                        else:
                            processing_stats["failed_pages"] += 1
                            
                        if not result.get("json_parsing_successful", True):
                            processing_stats["json_parsing_failures"] += 1
                
                print(f"   Completed processing {pdf_file} - {len([r for r in page_results if not isinstance(r, Exception)])} pages successful")
                
            except Exception as file_error:
                print(f"   Error processing file {pdf_file}: {str(file_error)}")
                logger.error(f"Error processing file {pdf_file}: {str(file_error)}")
                continue
        
        # Maintain original output format
        result = {
            "all_chunks": all_chunks,
            "entity_maps": entity_maps,
            "processing_stats": processing_stats
        }
        
        print("\n" + "="*60)
        print("ASYNC PER-PAGE EXTRACTION COMPLETED")
        print("="*60)
        print(f"FINAL STATISTICS:")
        print(f"   Processing mode: ASYNCHRONOUS")
        print(f"   Max concurrent pages: {max_concurrent}")
        print(f"   Files processed: {processing_stats['files_processed']}")
        print(f"   Total pages processed: {processing_stats['total_pages_processed']}")
        print(f"   Successful pages: {processing_stats['successful_pages']}")
        print(f"   Failed pages: {processing_stats['failed_pages']}")
        print(f"   JSON parsing failures: {processing_stats['json_parsing_failures']}")
        print(f"   Manual extraction fallbacks: {processing_stats['manual_extraction_fallbacks']}")
        print(f"   Success rate: {(processing_stats['successful_pages']/max(processing_stats['total_pages_processed'],1)*100):.1f}%")
        print(f"   Total chunks created: {len(all_chunks)}")
        print("="*60)
        
        logger.info(f"Async per-page extraction completed. Processed {processing_stats['successful_pages']} pages successfully")
        return result
        
    except Exception as e:
        print("\n" + "="*60)
        print("ASYNC PER-PAGE EXTRACTION FAILED")
        print("="*60)
        print(f"Error: {str(e)}")
        print(f"Error type: {type(e).__name__}")
        print("="*60)
        
        logger.error(f"Error in async per_page_extractor: {str(e)}")
        return {
            "all_chunks": [],
            "entity_maps": {},
            "processing_stats": {"error": str(e)}
        }
    
def format_payslip_response(
    extraction_result: Dict[str, Any],
    request_identifier: str = "",
    message_type_version: str = "1.0",
    field_list: Optional[List[str]] = None,
    grid_list: Optional[List[Dict[str, Any]]] = None,
    bu: Optional[str] = None,              
    version: Optional[str] = None 
) -> List[Dict[str, Any]]:
    """
    Format payslip extraction results into the new array-based response format.
    Each page gets its own response object in the array.
    
    Args:
        extraction_result: Result from per_page_extractor containing all_chunks
        request_identifier: Request ID for tracking
        message_type_version: Version of the message format
        field_list: List of requested field keys
        grid_list: List of grid configurations from request
        
    Returns:
        List of response objects, one per page
    """
    try:
        logger.info("Starting payslip response formatting...")
        
        all_chunks = extraction_result.get('all_chunks', [])
        if not all_chunks:
            logger.warning("No chunks found in extraction result")
            return []
        
        # Group chunks by page number
        pages_data = {}
        for chunk in all_chunks:
            if not chunk.get('llm_processing_successful', False):
                logger.warning(f"Skipping unsuccessful chunk for page {chunk.get('page', 'unknown')}")
                continue
                
            page_num = str(chunk.get('page', 1))
            if page_num not in pages_data:
                pages_data[page_num] = []
            pages_data[page_num].append(chunk)
        
        logger.info(f"Processing {len(pages_data)} pages for payslip response")
        print("pages_data keys:", pages_data.keys())
        print("pages_data content:", pages_data)
        # Create response array - one object per page
        response_array = []
        
        for page_num in sorted(pages_data.keys(), key=lambda x: int(x)):
            page_chunks = pages_data[page_num]
            
            # Build response for this page
            page_response = {
                "bu": bu or "",                          # ✅ NEW FIELD
                "version": version or "",                # ✅ NEW FIELD
                # "messageTypeVersion": message_type_version,
                # "requestIdentifier": request_identifier,
                "fieldValuesList": [],
                "gridValuesList": []
            }
            
            # Extract field values and grid values from all chunks on this page
            for chunk in page_chunks:
                llm_result = chunk.get('llm_result', {})
                document_id = chunk.get('document_id', '1')
                # print(f"llm_result for page {page_num}:", llm_result)
                logger.info("llm result for page", extra={"page": page_num, "llm_result": llm_result})
                print("llm_result_type:", type(llm_result[0]))
                if isinstance(llm_result[0], dict):
                    # Process regular fields
                    field_values_list = extract_field_values(
                        llm_result[0], 
                        document_id, 
                        page_num,
                        field_list
                    )
                    print(f"Extracted field values for page {page_num}: {field_values_list}")   
                    page_response['fieldValuesList'].extend(field_values_list)
                    
                    # Process grid/table data
                    grid_values_list = extract_grid_values(
                        llm_result,
                        document_id,
                        page_num,
                        grid_list
                    )
                    page_response['gridValuesList'].extend(grid_values_list)
                    print(f"Extracted grid values for page {page_num}: {grid_values_list}")
            # Deduplicate fields on this page
            page_response['fieldValuesList'] = deduplicate_fields(page_response['fieldValuesList'])
            
            response_array.append(page_response)
        
        logger.info(f"Successfully formatted {len(response_array)} page responses")
        print("Final formatted response array:", response_array)
        return response_array
        
    except Exception as e:
        logger.error(f"Error formatting payslip response: {str(e)}")
        raise

def extract_field_values(
    llm_result: Dict[str, Any],
    document_id: str,
    page_number: str,
    field_list: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """
    Extract regular field values from LLM result for a single page.
    
    Args:
        llm_result: Parsed LLM response containing extracted data
        document_id: Document identifier
        page_number: Page number
        field_list: List of field keys to extract (if None, extract all)
        
    Returns:
        List of field value objects
    """
    field_values_list = []
    print(f"Extracting field values for document {document_id}, page {page_number}")
    #print(f"llm_result keys: {list(llm_result.keys())}")
    # print(f"field_list: {field_list}")
    # print("llm_result content:", llm_result)
    # If field_list is provided, only extract those fields
    # Otherwise extract all non-grid fields from llm_result
    fields_to_process = field_list if field_list else llm_result.keys()
    # print("fields_to_process:", fields_to_process)

    for field_key in fields_to_process:
        # print(f"Processing field_key: {field_key}")
        # Skip grid/table fields (they're handled separately)
        if 'table' in field_key.lower() or 'grid' in field_key.lower():
            continue
        #field_key = field_key.upper() 
        # print("field_key after upper():", field_key)   
        if field_key in llm_result:
            # print("inside 2")
            value = llm_result[field_key]
            # print(f"Extracting field '{field_key}' with value: {value}")
            # Handle different value types
            if value is None or value == "":
                retrieved_value = ""
            elif isinstance(value, (list, dict)):
                # Skip complex objects that should be in grids
                continue
            else:
                retrieved_value = str(value)
            
            field_values_list.append({
                "fieldKey": field_key,
                "fieldValues": [{
                    "documentId": document_id,
                    "retrievedValue": retrieved_value,
                    "confidenceScore": "",
                    "pageNumber": page_number,
                    "sectionName": ""
                }]
            })
    
    return field_values_list


def extract_grid_values(
    llm_result: Dict[str, Any],
    document_id: str,
    page_number: str,
    grid_list: Optional[List[Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    """
    Extract grid/table values from LLM result for a single page.
    
    Args:
        llm_result: Parsed LLM response containing extracted data
        document_id: Document identifier
        page_number: Page number
        grid_list: List of grid configurations from request
        
    Returns:
        List of grid value objects
    """
    grid_values_list = []
    # print("inside grid")
    if not grid_list:
        # Try to auto-detect tables in the LLM result
        print("auto-detecting tables in llm_result")
        grid_list = auto_detect_tables(llm_result)
    
    # print("grid_list:", grid_list)
    for grid_config in grid_list:
        grid_key = grid_config.get('gridKey', '')
        grid_field_list = grid_config.get('fieldList', [])
        # print(f"Processing grid_key: {grid_key} with fields: {grid_field_list}")
        # Look for this grid's data in the LLM result
        # Could be under grid_key, grid_key + "_table", or similar variations
        table_data = None
        possible_keys = [
            grid_key,
            f"{grid_key}_table",
            f"{grid_key}Table",
            grid_key.replace('_', ''),
        ]
        for key in possible_keys:
            # print("checking key:", key)
            if key in llm_result[0]:
                # print(f"Found table data for key: {key}")
                table_data = llm_result[0][key]
                break
        
        # print("table_data:", table_data)
        if not table_data:
            logger.debug(f"No table data found for grid '{grid_key}' on page {page_number}")
            continue
        
        # Process table data into rows
        rows = parse_table_data(table_data, grid_field_list, document_id, page_number)
        
        if rows:
            grid_values_list.append({
                "gridKey": grid_key,
                "documentId": document_id,
                "pageNumber": page_number,
                "sectionName": "",
                "confidenceScore": "",
                "rowList": rows
            })
    
    return grid_values_list


def parse_table_data(
    table_data: Any,
    field_list: List[Dict[str, Any]],
    document_id: str,
    page_number: str
) -> List[Dict[str, Any]]:
    """
    Parse table data into structured rows.
    
    Args:
        table_data: Raw table data from LLM (could be list, dict, etc.)
        field_list: List of field configurations for this grid
        document_id: Document identifier
        page_number: Page number
        
    Returns:
        List of row objects
    """
    rows = []
    
    # Handle different table data formats
    if isinstance(table_data, list):
        # List of rows (most common format)
        for idx, row_data in enumerate(table_data, start=1):
            row = create_row_from_data(row_data, field_list, document_id, page_number, idx)
            if row:
                rows.append(row)
    
    elif isinstance(table_data, dict):
        # Dictionary format - could be key-value pairs or nested structure
        # Try to convert to rows
        if all(isinstance(v, (list, dict)) for v in table_data.values()):
            # Nested structure - each value is a column
            # Transpose to rows
            rows = transpose_dict_to_rows(table_data, field_list, document_id, page_number)
        else:
            # Single row as dict
            row = create_row_from_data(table_data, field_list, document_id, page_number, 1)
            if row:
                rows.append(row)
    
    return rows


def create_row_from_data(
    row_data: Any,
    field_list: List[Dict[str, Any]],
    document_id: str,
    page_number: str,
    order: int
) -> Optional[Dict[str, Any]]:
    """
    Create a single row object from raw data.
    
    Args:
        row_data: Raw data for this row (dict or other)
        field_list: List of field configurations
        document_id: Document identifier
        page_number: Page number
        order: Row order/index
        
    Returns:
        Row object or None if no valid data
    """
    if not isinstance(row_data, dict):
        logger.warning(f"Unexpected row data type: {type(row_data)}")
        return None
    
    field_values_list = []
    
    for field_config in field_list:
        field_key = field_config.get('fieldKey', '')
        
        # Try to find the value in row_data (case-insensitive)
        value = None
        for key in row_data.keys():
            if key.lower() == field_key.lower() or key.replace('_', '').lower() == field_key.replace('_', '').lower():
                value = row_data[key]
                break
        
        # Create field value entry
        retrieved_value = ""
        if value is not None and value != "":
            retrieved_value = str(value)
        
        field_values_list.append({
            "fieldKey": field_key,
            "fieldValues": [{
                "documentId": document_id,
                "retrievedValue": retrieved_value,
                "confidenceScore": "",
                "pageNumber": page_number,
                "sectionName": ""
            }]
        })
    
    return {
        "order": str(order),
        "documentId": document_id,
        "pageNumber": page_number,
        "sectionName": "",
        "confidenceScore": "",
        "fieldValuesList": field_values_list
    }

def transpose_dict_to_rows(
    table_dict: Dict[str, Any],
    field_list: List[Dict[str, Any]],
    document_id: str,
    page_number: str
) -> List[Dict[str, Any]]:
    """
    Transpose a dictionary with column-based data into row-based format.
    """
    rows = []
    
    # Find the maximum length among all columns
    max_length = 0
    column_data = {}
    
    for field_config in field_list:
        field_key = field_config.get('fieldKey', '')
        for key, values in table_dict.items():
            if key.lower() == field_key.lower():
                if isinstance(values, list):
                    column_data[field_key] = values
                    max_length = max(max_length, len(values))
                break
    
    # Create rows by combining values at each index
    for i in range(max_length):
        row_data = {}
        for field_key, values in column_data.items():
            row_data[field_key] = values[i] if i < len(values) else ""
        
        row = create_row_from_data(row_data, field_list, document_id, page_number, i + 1)
        if row:
            rows.append(row)
    
    return rows


def auto_detect_tables(llm_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Auto-detect table structures in LLM result when grid_list is not provided.
    
    Args:
        llm_result: Parsed LLM response
        
    Returns:
        List of auto-detected grid configurations
    """
    detected_grids = []
    
    for key, value in llm_result.items():
        # Look for keys that suggest table data
        if any(indicator in key.lower() for indicator in ['table', 'grid', 'list', 'rows']):
            if isinstance(value, (list, dict)):
                # Try to infer field structure
                field_list = infer_field_list(value)
                if field_list:
                    detected_grids.append({
                        'gridKey': key,
                        'gridName': key,
                        'fieldList': field_list
                    })
    
    return detected_grids


def infer_field_list(table_data: Any) -> List[Dict[str, Any]]:
    """
    Infer field list from table data structure.
    """
    field_list = []
    
    if isinstance(table_data, list) and table_data:
        # Get fields from first row
        first_row = table_data[0]
        if isinstance(first_row, dict):
            for key in first_row.keys():
                field_list.append({
                    'fieldKey': key,
                    'fieldName': key,
                    'fieldType': 'string'
                })
    
    elif isinstance(table_data, dict):
        # Get fields from dict keys
        for key in table_data.keys():
            field_list.append({
                'fieldKey': key,
                'fieldName': key,
                'fieldType': 'string'
            })
    
    return field_list


def deduplicate_fields(field_values_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove duplicate field entries, keeping unique field keys.
    """
    seen_keys = {}
    
    for field_entry in field_values_list:
        field_key = field_entry.get('fieldKey', '')
        if field_key not in seen_keys:
            seen_keys[field_key] = field_entry
        else:
            # Merge field values if same key appears multiple times
            existing_values = seen_keys[field_key].get('fieldValues', [])
            new_values = field_entry.get('fieldValues', [])
            seen_keys[field_key]['fieldValues'] = existing_values + new_values
    
    return list(seen_keys.values())
