import os
import asyncio
from typing import Dict, Any, List

import boto3
from botocore.config import Config

from aws_lambda_powertools import Logger
logger = Logger(service="event-processor-v3-langgraph")

class AwsTextractOCR:
    """
    AWS Textract OCR service for Brazil documents.
    Uses IAM role credentials from Lambda.
    OCR engine selection is controlled outside via OCR_TECH env.
    """

    def __init__(self, region_name: str | None = None):
        # Use Lambda region by default
        self.region = region_name or os.getenv("AWS_REGION", "us-east-1")
        logger.info(f"AwsTextractOCR initialized with region: {self.region}")

        # Optional proxy support
        proxy_http = os.getenv("PROXY_HTTP")
        proxy_https = os.getenv("PROXY_HTTPS")

        proxies = None
        if proxy_http or proxy_https:
            proxies = {
                "http": proxy_http,
                "https": proxy_https,
            }

        self.config = Config(
            proxies=proxies,
            retries={"max_attempts": 10, "mode": "standard"},
            connect_timeout=50,
            read_timeout=60,
        )

        self.client = boto3.client(
            "textract",
            region_name=self.region,
            config=self.config,
        )

    async def extract_from_bytes(self, file_bytes: bytes, filename: str, s3_bucket: str = None, s3_key: str = None) -> Dict[str, Any]:
        ext = filename.lower().split(".")[-1]
        file_size = len(file_bytes)
        first_bytes = file_bytes[:16].hex()
        logger.info(
            f"File info - name: {filename}, type: {ext}, size: {file_size} bytes, first 16 bytes (hex): {first_bytes}"
        )
        logger.info(f"Starting extraction for file: {filename} with extension: {ext}")

        if ext in ("jpg", "jpeg", "png"):
            logger.debug("File detected as image, using _extract_image")
            return await self._extract_image(file_bytes, filename)

        if ext in ("pdf", "tiff"):
            logger.info("File detected as PDF/TIFF, using _extract_pdf")
            logger.info(
                f"PDF/TIFF extraction input - s3_bucket: {s3_bucket}, s3_key: {s3_key}, filename: {filename}"
            )
            if s3_bucket and s3_key:
                return await self._extract_pdf(s3_bucket, s3_key, filename)
            else:
                logger.error("s3_bucket and s3_key must be provided for PDF/TIFF async extraction")
                raise ValueError("s3_bucket and s3_key must be provided for PDF/TIFF async extraction")

        logger.error(f"Unsupported file type for AWS Textract OCR: {filename}")
        raise ValueError(f"Unsupported file type for AWS Textract OCR: {filename}")
    
    async def _extract_image(self, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        response = await asyncio.to_thread(
            self.client.detect_document_text,
            Document={"Bytes": file_bytes},
        )
        logger.debug(f"Textract response for image: {response}")

        lines = [
            block["Text"]
            for block in response.get("Blocks", [])
            if block["BlockType"] == "LINE"
        ]

        text = "\n".join(lines)
        
        logger.info(f"Extraction from image {filename} successful")

        return {
            "filename": filename,
            "file_type": "image",  # or "image/ocr" if you want to be explicit
            "total_pages": 1,
            "pages": [
                {
                    "page_number": 1,
                    "page_content": text,
                }
            ],
            "extracted_text": text,
            "extraction_method": "aws_textract_image",
            "success": True,
        }

    async def _extract_pdf(self, s3_bucket: str, s3_key: str, filename: str) -> Dict[str, Any]:
        """
        Use async Textract for PDFs/TIFFs, grouping by Page.
        Requires S3 upload.
        """
        logger.info(f"Extracting text from PDF: {filename} using async textract")
        response = await asyncio.to_thread(
            self.client.start_document_text_detection,
            DocumentLocation={'S3Object': {'Bucket': s3_bucket, 'Name': s3_key}}
        )
        job_id = response['JobId']

        # Poll for results
        while True:
            result = await asyncio.to_thread(
                self.client.get_document_text_detection,
                JobId=job_id
            )
            status = result['JobStatus']
            if status in ['SUCCEEDED', 'FAILED']:
                break
            await asyncio.sleep(2)

        if status == 'FAILED':
            logger.error(f"Textract async job failed for PDF: {filename}")
            raise Exception(f"Textract async job failed for PDF: {filename}")

        blocks = result.get("Blocks", [])
        # Handle pagination if NextToken is present
        next_token = result.get("NextToken", None)
        while next_token:
            next_result = await asyncio.to_thread(
                self.client.get_document_text_detection,
                JobId=job_id,
                NextToken=next_token
            )
            blocks.extend(next_result.get("Blocks", []))
            next_token = next_result.get("NextToken", None)

        # Group text by page number
        page_map: Dict[int, List[str]] = {}
        for block in blocks:
            if block["BlockType"] == "LINE":
                page_num = block.get("Page", 1)
                page_map.setdefault(page_num, []).append(block["Text"])

        pages: List[Dict[str, Any]] = []
        full_text_parts: List[str] = []

        for page_num, lines in sorted(page_map.items()):
            page_text = "\n".join(lines)
            pages.append(
                {
                    "page_number": page_num,
                    "page_content": page_text,
                }
            )
            full_text_parts.append(page_text)

        full_text = "\n".join(full_text_parts)
        logger.info(f"Extraction from PDF {filename} successful, total pages: {len(pages)}")
        logger.info(f"Extracted text for PDF {filename}:\n{full_text}")
        return {
            "filename": filename,
            "file_type": "pdf",
            "total_pages": len(pages),
            "pages": pages,
            "extracted_text": full_text,
            "extraction_method": "aws_textract_pdf_async",
            "success": True,
        }