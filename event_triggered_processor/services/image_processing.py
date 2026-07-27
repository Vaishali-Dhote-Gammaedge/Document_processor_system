import fitz
import base64
import os
import asyncio
import numpy as np
from PIL import Image, ImageOps, ImageFilter, ImageEnhance
import aiohttp
import json
import ssl
# from services.llm_service import LLMService
from services.llm_service_bedrock import LLMService
from services.llm_usage_logger import write_llm_usage
from services.config import AzureConfig, BedrockConfig
import logging
import time
from typing import Optional
import traceback
# Environment variables
SECRETS_NAME = os.environ.get('SECRETS_NAME', 'olympus/staging')
AWS_REGION = os.environ.get('AWS_REGION', 'us-east-1')

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def compute_laplacian_variance(image: Image.Image) -> float:
    """Compute Laplacian variance as a sharpness proxy, with noise filtering."""
    gray = image.convert("L")
    
    # Apply light Gaussian blur to remove noise before edge detection
    gray_smoothed = gray.filter(ImageFilter.GaussianBlur(radius=1))
    
    arr = np.asarray(gray_smoothed, dtype=np.float32)

    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0

    center = arr[1:-1, 1:-1]
    laplacian = (
        -4.0 * center
        + arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
    )
    return float(laplacian.var())


def compute_image_quality_score(image: Image.Image, laplacian_reference: float = 100.0) -> tuple[float, float]:
    """Return normalized quality score (0-1) and raw Laplacian variance."""
    if laplacian_reference <= 0:
        laplacian_reference = 100.0

    laplacian_variance = compute_laplacian_variance(image)
    score = max(0.0, min(1.0, laplacian_variance / float(laplacian_reference)))
    return score, laplacian_variance


def enhance_image_for_text(image: Image.Image) -> Image.Image:
    """Apply a lightweight enhancement chain for OCR/LLM readability."""
    working = image.convert("RGB")
    working = working.filter(ImageFilter.MedianFilter(size=3))  # Step 1: Denoise first
    working = ImageOps.autocontrast(working)                     # Step 2: Spread tones on clean image
    working = ImageEnhance.Sharpness(working).enhance(2.5)       # Step 3: Sharpen
    return working


def quality_gate_enhance_image(
    image: Image.Image,
    threshold: float = 0.5,
    laplacian_reference: float = 100.0,
    context: str = "image_quality_gate",
    document_id: Optional[str] = None,
) -> tuple[Image.Image, dict]:
    """
    Binary quality gate:
    - score >= threshold: skip enhancement
    - score < threshold: apply enhancement

    Args:
        image: PIL Image to evaluate and optionally enhance
        threshold: Quality score threshold (0-1). Enhance if score < threshold
        laplacian_reference: Reference variance for normalization
        context: Context label for logging
        document_id: Optional document ID for logging identification
    """
    score, laplacian_variance = compute_image_quality_score(
        image=image,
        laplacian_reference=laplacian_reference
    )

    threshold = max(0.0, min(1.0, threshold))
    should_enhance = score < threshold

    output_image = enhance_image_for_text(image) if should_enhance else image

    meta = {
        "context": context,
        "quality_score": round(score, 6),
        "laplacian_variance": round(laplacian_variance, 6),
        "threshold": threshold,
        "enhanced": should_enhance,
        "input_size": image.size,
        "output_size": output_image.size,
    }

    return output_image, meta


def draw_table_lines_on_page(
    page,
    cell_color: tuple = (0.13, 0.47, 0.71),   # blue  – cell borders
    table_color: tuple = (0.84, 0.15, 0.16),  # red   – outer table border
    line_width: float = 0.6,
    snap_tolerance: float = 3.0,
    join_tolerance: float = 3.0,
    col_fill_colors: tuple = (
        (0.85, 0.93, 1.0),   # light blue  – even columns (0-indexed)
        (0.93, 1.0, 0.88),   # light green – odd columns
    ),
    col_fill_opacity: float = 0.35,
) -> int:
    """
    Draw table grid-lines and alternating column fills onto a fitz.Page (in-place).

    Uses PyMuPDF's find_tables() to detect tables from their underlying vector
    drawing commands (lines/rectangles).  For each detected table:
      - A coloured rectangle is drawn around the outer bounding box.
      - Alternating columns are filled with a light tint so the LLM can clearly
        distinguish which column each value belongs to.
      - Every individual cell boundary is drawn so the LLM can clearly see
        row / column structure.

    Parameters
    ----------
    page             : fitz.Page  – mutated in-place; call before get_pixmap()
    cell_color       : RGB 0-1 tuple for cell boundary lines (default: blue)
    table_color      : RGB 0-1 tuple for the outer table rectangle (default: red)
    line_width       : stroke width in PDF points
    snap_tolerance   : tolerance for snapping near-aligned lines into a grid
    join_tolerance   : tolerance for closing small gaps at line-end joins
    col_fill_colors  : pair of RGB 0-1 tuples used to tint alternating columns
    col_fill_opacity : 0-1 opacity of the column fill (keep low to preserve text)

    Returns
    -------
    Number of tables found and drawn on the page.
    """
    try:
        tab_finder = page.find_tables(
            snap_tolerance=snap_tolerance,
            join_tolerance=join_tolerance,
        )
        tables = tab_finder.tables
    except Exception:
        tables = []

    for table in tables:
        # ── Outer bounding box ──────────────────────────────────────────────
        tb = fitz.Rect(table.bbox)
        page.draw_rect(tb, color=table_color, width=line_width * 1.5, fill=None)

        # ── Collect unique column x-boundaries from cell bboxes ────────────
        x_coords = set()
        for cell in table.cells:
            if cell is None:
                continue
            x0, y0, x1, y1 = cell
            x_coords.add(round(x0, 1))
            x_coords.add(round(x1, 1))
        col_xs = sorted(x_coords)          # e.g. [50, 150, 250, 350]

        # ── Fill alternating column stripes across the full table height ────
        table_y0 = tb.y0
        table_y1 = tb.y1
        for col_idx in range(len(col_xs) - 1):
            fill_color = col_fill_colors[col_idx % len(col_fill_colors)]
            stripe = fitz.Rect(col_xs[col_idx], table_y0, col_xs[col_idx + 1], table_y1)
            page.draw_rect(
                stripe,
                color=None,
                fill=fill_color,
                fill_opacity=col_fill_opacity,
            )

        # ── Individual cell borders (drawn on top of fills) ─────────────────
        for cell in table.cells:
            if cell is None:
                continue
            cr = fitz.Rect(cell)
            page.draw_rect(cr, color=cell_color, width=line_width, fill=None)

    return len(tables)


def extract_page_images(pdf_path, output_folder="page_images", dpi=300):
    """
    Render each page of a PDF into an image.
    Works even when embedded images are not extractable.
    """
    os.makedirs(output_folder, exist_ok=True)
    doc = fitz.open(pdf_path)

    image_infos = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(dpi=dpi)

        img_path = os.path.join(output_folder, f"page_{page_num+1}.png")
        pix.save(img_path)

        with open(img_path, "rb") as f:
            img_data = f.read()

        image_infos.append({
            'data': img_data,
            'page': page_num + 1,
            'index': 1,
            'path': img_path,
            'format': 'png'
        })

        logger.info(f"Saved page {page_num+1} as image: {img_path}")

    doc.close()
    return image_infos


def extract_data_with_llm(image_data, prompt="Extract all text and data from this image", job_id=None, purpose=None):
    """
    DEPRECATED: Synchronous wrapper for backward compatibility.
    Use extract_data_with_llm_async for new code.
    """
    try:
        loop = asyncio.get_running_loop()
        # We're in async context, need to run synchronously
        import concurrent.futures
        
        def run_async_extraction():
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(
                    extract_data_with_llm_async(image_data, prompt, job_id=job_id, purpose=purpose)
                )
            finally:
                new_loop.close()
        
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(run_async_extraction)
            return future.result(timeout=60)
            
    except RuntimeError:
        # No event loop running, use asyncio.run
        traceback.print_exc()
        return asyncio.run(extract_data_with_llm_async(image_data, prompt, job_id=job_id, purpose=purpose))


async def extract_data_with_llm_async(image_data, prompt="Extract all text and data from this image", type_hint: Optional[str] = "image", system_prompt: Optional[str] = None, job_id: Optional[str] = None, purpose: Optional[str] = None):
    """
    Async version: Send image to LLM for data extraction using Azure OpenAI vision model.
    Uses the existing LLMService infrastructure.
    """
    try:
        
        # Validate inputs
        if not image_data:
            return "Error: No image data provided"
        
        if not prompt:
            prompt = "Extract all text and data from this image"
        
        # Load Azure config
        try:
            config = AzureConfig.from_env()
        except (ValueError, KeyError):
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)
        
        # Create LLM service
        llm_service = LLMService(config=config)
        if type_hint!="text":
        # Encode image to base64
            base64_image = base64.b64encode(image_data).decode('utf-8')
            logger.info("here is the prompt", extra= {"prompt": prompt})
            # Create vision message with image
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{base64_image}"}
                        }
                    ]
                },
                {
            "role": "system",
            "content": system_prompt or "You are a helpful AI assistant." 
                }
                ]
        else:
            logger.info("here is the prompt", extra= {"prompt": prompt})
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}]
                }
            ]

        # Call LLM with vision model asynchronously
        response = await llm_service.chat_completion(
            messages=messages,
            model="gpt-4.1-mini_2025-04-14-pgo-emea",  # Vision model
            response_format=None,  # No JSON format for vision
            max_tokens=1000,
            job_id=job_id,
            purpose=purpose,
        )
        
        logger.info(f"Response type: {type(response)}")
        logger.info(f"Response content: {response}")
        
        result = response.get("content", "")
        
        logger.info(f"Result: {result}")
        
        # Ensure we never return None
        if result is None or result == "":
            return "Error: LLM returned empty response"
        
        return result

    except Exception as e:
        traceback.print_exc()
        error_msg = f"Error processing image with LLM: {str(e)}"
        logger.error(f"LLM extraction error: {error_msg}")
        return error_msg
    

async def extract_data_with_llm_async_list(image_data_list, prompt="Extract all text and data from this image", type_hint: Optional[str] = "image", logger=logger, system_prompt: Optional[str] = None):
    """
    Async version: Send image to LLM for data extraction using Azure OpenAI vision model.
    Uses the existing LLMService infrastructure.
    """
    try:
        
        # Validate inputs
        if len(image_data_list) == 0:
            return "Error: No image data provided"
        
        if not prompt:
            prompt = "Extract all text and data from this image"
        
        # Load Azure config
        try:
            config = AzureConfig.from_env()
        except (ValueError, KeyError):
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)
        
        # Create LLM service
        llm_service = LLMService(config=config)
        if type_hint!="text":
        # Encode image to base64
            def image_to_data_url(image_data):
                base64_image = base64.b64encode(image_data).decode('utf-8')
                return f"data:image/png;base64,{base64_image}"
            images_b64 = [image_to_data_url(path) for path in image_data_list]
            logger.info("here is the prompt", extra= {"prompt": prompt})
                # Build the content list for the LLM call
            content = [{"type": "text", "text": prompt}]
            for img_b64 in images_b64:
                content.append({"type": "image_url", "image_url": {"url": img_b64}})
                    # Create vision message with image
            messages = [
                {
            "role": "system",
            "content": system_prompt or "You are a helpful AI assistant." 
                },
                {
                    "role": "user",
                    "content": content,
                }
            ]
            # logger.info("here is the messages", extra= {"messages": messages})
        else:
            # logger.info("here is the prompt", extra= {"prompt": prompt})
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}]
                }
            ]

        # Call LLM with vision model asynchronously
        response = await llm_service.chat_completion(
            messages=messages,
            model="gpt-4.1-mini_2025-04-14-pgo-emea",  # Vision model
            response_format=None,
            temperature=0.2,    # No JSON format for vision
            max_tokens=1000
        )
        # print(messages)
        # logger.info("here is the messages", extra= {"messages": messages})
        logger.info(f"Response type: {type(response)}")
        logger.info(f"Response content: {response}")
        
        result = response.get("content", "")
        
        logger.info("Result from llm call", extra={"result": result})
        
        # Ensure we never return None
        if result is None or result == "":
            return "Error: LLM returned empty response"
        
        return result

    except Exception as e:
        traceback.print_exc()
        error_msg = f"Error processing image with LLM: {str(e)}"
        logger.error(f"LLM extraction error: {error_msg}")
        return error_msg
    



def extract_data_with_llm_bedrock(image_data, prompt="Extract all text and data from this image"):
    """
    DEPRECATED: Synchronous wrapper for backward compatibility.
    Use extract_data_with_llm_async for new code.
    """
    try:
        loop = asyncio.get_running_loop()
        # We're in async context, need to run synchronously
        import concurrent.futures
        
        def run_async_extraction():
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(
                    extract_data_with_llm_async(image_data, prompt)
                )
            finally:
                new_loop.close()
        
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(run_async_extraction)
            return future.result(timeout=60)
            
    except RuntimeError:
        # No event loop running, use asyncio.run
        traceback.print_exc()
        return asyncio.run(extract_data_with_llm_async(image_data, prompt))


async def extract_data_with_llm_async_bedrock(image_data, prompt="Extract all text and data from this image", type_hint: Optional[str] = "image"):
    """
    Async version: Send image to Bedrock LLM for data extraction.
    Uses direct API calls to Bedrock via AI Gateway.
    """
    try:
        # Validate inputs
        if not image_data:
            return "Error: No image data provided"
        
        if not prompt:
            prompt = "Extract all text and data from this image"
        
        # Load Bedrock config
        try:
            config = BedrockConfig.from_env()
        except (ValueError, KeyError):
            config = BedrockConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)
        
        # Create LLM service to get token
        llm_service = LLMService(config=config)
        bearer_token = llm_service.token['access_token']
        
        # Get endpoint and model from environment/config
        aigw_endpoint = config.bedrock_endpoint or os.environ.get("BEDROCK_ENDPOINT", "https://aigateway-amrs-nonprod-preview.oneadp.com/v0/r1")
        bedrock_model = config.bedrock_deployment or os.environ.get("BEDROCK_DEPLOYMENT", "anthropic.claude-3-7-sonnet-20250219-v1:0-pgo")  
        max_tokens = config.max_tokens
        temperature = config.temperature
        api_type = "converse"
        
        # Build request body in Bedrock format
        if type_hint != "text":
            # Encode image to base64
            base64_image = base64.b64encode(image_data).decode('utf-8')
            logger.info("here is the prompt", extra={"prompt": prompt})
            
            request_body = {
                "inferenceConfig": {
                    "maxTokens": 60000,
                    "temperature": 0.0
                },
                "system": [
                    {"text": "You are a helpful AI assistant."}
                ],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "image": {
                                    "format": "png",
                                    "source": {
                                        "bytes": base64_image
                                    }
                                }
                            },
                            {
                                "text": prompt
                            }
                        ]
                    }
                ]
            }
        else:
            logger.info("here is the prompt", extra={"prompt": prompt})
            request_body = {
                "inferenceConfig": {
                    "maxTokens": 60000,
                    "temperature": 0.0
                },
                "system": [
                    {"text": "You are a helpful AI assistant."}
                ],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"text": prompt}
                        ]
                    }
                ]
            }
        
        # Make async API call
        url = f"{aigw_endpoint}/model/{bedrock_model}/{api_type}"
        headers = {
            "Authorization": f"Bearer {bearer_token}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        
        # Create SSL context
        ssl_context = ssl.create_default_context(cafile=config.cert_path) if config.cert_path else ssl.create_default_context()
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                headers=headers,
                data=json.dumps(request_body),
                timeout=aiohttp.ClientTimeout(total=300),
                ssl=ssl_context
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise Exception(f"Bedrock API call failed: {resp.status} {text}")
                
                response_json = await resp.json()
        
        # Extract result from response
        result = response_json["output"]["message"]["content"][0]["text"]
        
        logger.info(f"Result: {result}")
        
        # Ensure we never return None
        if result is None or result == "":
            return "Error: LLM returned empty response"
        
        return result

    except Exception as e:
        traceback.print_exc()
        error_msg = f"Error processing image with LLM: {str(e)}"
        logger.error(f"LLM extraction error: {error_msg}")
        return error_msg
    

async def extract_data_with_llm_async_list_bedrock(image_data_list, prompt="Extract all text and data from this image", type_hint: Optional[str] = "image", logger=logger, job_id: Optional[str] = None, purpose: Optional[str] = None):
    """
    Async version: Send multiple images to Bedrock LLM for data extraction.
    Uses direct API calls to Bedrock via AI Gateway.
    """
    try:
        # Validate inputs
        if len(image_data_list) == 0:
            return "Error: No image data provided"
        
        if not prompt:
            prompt = "Extract all text and data from this image"
        
        # Load Bedrock config
        try:
            config = BedrockConfig.from_env()
        except (ValueError, KeyError):
            config = BedrockConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)
        
        # Create LLM service to get token
        llm_service = LLMService(config=config)
        bearer_token = llm_service.token['access_token']
        
        # Get endpoint and model from environment/config
        aigw_endpoint = os.environ.get("BEDROCK_ENDPOINT", "https://aigateway-amrs-nonprod-preview.oneadp.com/v0/r1")
        bedrock_model = os.environ.get("BEDROCK_DEPLOYMENT", "anthropic.claude-3-7-sonnet-20250219-v1:0-pgo")
        max_tokens = config.max_tokens
        temperature = config.temperature
        api_type = "converse"
        
        # Build request body in Bedrock format
        if type_hint != "text":
            # Build content array with text prompt and all images
            content = []
            
            # Add images first
            for image_data in image_data_list:
                base64_image = base64.b64encode(image_data).decode('utf-8')
                content.append({
                    "image": {
                        "format": "png",
                        "source": {
                            "bytes": base64_image
                        }
                    }
                })
            
            # Add text prompt after images
            content.append({"text": prompt})
            
            logger.info("here is the prompt", extra={"prompt": prompt})
            
            request_body = {
                "inferenceConfig": {
                    "maxTokens": 60000,
                    "temperature": 0.0
                },
                "system": [
                    {"text": "You are a helpful AI assistant."}
                ],
                "messages": [
                    {
                        "role": "user",
                        "content": content
                    }
                ]
            }
        else:
            logger.info("here is the prompt", extra={"prompt": prompt})
            request_body = {
                "inferenceConfig": {
                    "maxTokens": 60000,
                    "temperature": 0.0
                },
                "system": [
                    {"text": "You are a helpful AI assistant."}
                ],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"text": prompt}
                        ]
                    }
                ]
            }
        
        # Make async API call
        _t0 = time.perf_counter()
        url = f"{aigw_endpoint}/model/{bedrock_model}/{api_type}"
        headers = {
            "Authorization": f"Bearer {bearer_token}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        
        # Create SSL context
        ssl_context = ssl.create_default_context(cafile=config.cert_path) if config.cert_path else ssl.create_default_context()
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                headers=headers,
                data=json.dumps(request_body),
                timeout=aiohttp.ClientTimeout(total=300),
                ssl=ssl_context
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise Exception(f"Bedrock API call failed: {resp.status} {text}")
                
                response_json = await resp.json()
        _duration_ms = (time.perf_counter() - _t0) * 1000

        logger.info(f"Response type: {type(response_json)}")
        logger.info(f"Response content: {response_json}")

        # Capture token usage for cost tracking. Bedrock names tokens
        bedrock_usage = response_json.get("usage") or {}
        write_llm_usage(
            {
                "model": bedrock_model,
                "usage": {
                    "prompt_tokens": bedrock_usage.get("inputTokens", 0),
                    "completion_tokens": bedrock_usage.get("outputTokens", 0),
                    "total_tokens": bedrock_usage.get("totalTokens", 0),
                },
            },
            job_id=job_id,
            llm_app_id=getattr(config, "client_id", None),
            provider="bedrock",
            purpose=purpose,
            status="SUCCESS",
            duration_ms=_duration_ms,
        )
        # Extract result from response
        result = response_json["output"]["message"]["content"][0]["text"]
        
        logger.info("Result from llm call", extra={"result": result})
        
        # Ensure we never return None
        if result is None or result == "":
            return "Error: LLM returned empty response"
        
        return result

    except Exception as e:
        traceback.print_exc()
        error_msg = f"Error processing image with LLM: {str(e)}"
        logger.error(f"LLM extraction error: {error_msg}")
        write_llm_usage(
            None,
            job_id=job_id,
            llm_app_id=getattr(config, "client_id", None) if 'config' in locals() else None,
            provider="bedrock",
            purpose=purpose,
            status="FAILED",
            duration_ms=(time.perf_counter() - _t0) * 1000 if '_t0' in dir() else None,
        )
        return error_msg