"""
Document Text Extraction Service.

Extracts text from various document formats:
- PDF (pdfplumber + AWS Textract fallback)
- DOCX (python-docx)
- XLSX (openpyxl)
- TXT (plain text)
- Images (AWS Textract OCR)

Features:
- Multi-format support
- Async/await for performance
- AWS Textract integration for scanned PDFs and images
- Structured JSON output with page information
- Error handling and fallback strategies
"""

import os
import json
import asyncio
from typing import Dict, Any, Optional, List
from pathlib import Path
import logging

# PDF Processing
import pdfplumber
import pymupdf4llm

# DOCX Processing
import docx

# Excel Processing
import openpyxl

# AWS Textract (for OCR and scanned documents)
import boto3
from botocore.exceptions import ClientError

from .aws_extractor import AwsTextractOCR
from .azure_extractor import AzureDocumentIntelligenceOCR

from aws_lambda_powertools import Logger
logger = Logger(service="event-processor-v3-langgraph")


class DocumentExtractor:
    """
    Multi-format document text extractor.
    
    Supports:
    - PDF (pdfplumber with Textract fallback)
    - DOCX (python-docx)
    - XLSX (openpyxl)
    - TXT (plain text)
    - Images (Textract OCR)
    
    Example:
        extractor = DocumentExtractor()
        
        # From file path
        result = await extractor.extract_from_file("document.pdf")
        
        # From bytes
        result = await extractor.extract_from_bytes(file_bytes, "document.pdf")
    """
    MIN_TEXT_LENGTH = 50

    def __init__(self, use_textract: bool = True, aws_region: str = "eu-west-3"):
        """
        Initialize document extractor.
        
        Args:
            use_textract: Whether to use AWS Textract for fallback
            aws_region: AWS region for Textract
        """
        self.use_textract = use_textract
        self.aws_region = aws_region
        self._textract_client = None
        # Brazil OCR selection via env (Dockerfile: ENV OCR_TECH=AWS or AZURE)
        self.brazil_ocr = os.getenv("OCR_TECH", "AWS").upper()  # "" / "AWS" / "AZURE"

        logger.info(f"OCR_TECH mode set to: {self.brazil_ocr}")
        # Lazy-initialized Brazil OCR services
        self._aws_ocr = None
        self._azure_ocr = None

    def _get_textract_client(self):
        """Get or create AWS Textract client (lazy initialization)."""
        if self._textract_client is None and self.use_textract:
            self._textract_client = boto3.client('textract', region_name=self.aws_region)
        return self._textract_client
    
    async def _extract_with_ocr(
        self, 
        file_bytes: bytes, 
        filename: str,
        context: str = "document",
        s3_bucket: str = None,
        s3_key: str = None,
        use_tables: bool = False
    ) -> Optional[Dict[str, Any]]:
        """
        Common OCR extraction using Brazil-specific services (AWS or Azure).
        
        Args:
            file_bytes: Document bytes to process
            filename: Original filename
            context: Context of the call (for logging: "scanned_pdf", "image", etc.)
        
        Returns:
            Extraction result dictionary if successful, None if no Brazil OCR configured
        
        Raises:
            Exception: If OCR extraction fails
        """
        # AWS Textract path
        if self.brazil_ocr == "AWS":
            try:
                logger.info(f"Using AWS Textract OCR for {context}: {filename}")
                
                # Lazy initialization
                if not self._aws_ocr:
                    self._aws_ocr = AwsTextractOCR(self.aws_region)
                logger.info(
                f"calling brazil aws ocr with this s3 values: {s3_bucket}, s3_key: {s3_key}, filename: {filename}"
            )
                ocr_result = await self._aws_ocr.extract_from_bytes(file_bytes, filename, s3_bucket=s3_bucket, s3_key=s3_key)
                logger.info(f"AWS Textract OCR successful for {context}: {filename}")
                logger.info(f"AWS Textract OCR result for {filename}: {ocr_result}")
                return ocr_result
            
            except Exception as e:
                logger.error(f"AWS Textract OCR failed for {context} {filename}: {str(e)}", exc_info=True)
                raise  # Re-raise to let caller handle fallback
        
        # Azure Document Intelligence path
        elif self.brazil_ocr == "AZURE":
            try:
                logger.info(f"Using Azure Document Intelligence OCR for {context}: {filename}")
                
                # Lazy initialization
                if not self._azure_ocr:
                    self._azure_ocr = AzureDocumentIntelligenceOCR()
                
                ocr_result = await self._azure_ocr.extract_from_bytes(file_bytes, filename, use_tables=use_tables)
                logger.info(f"Azure Document Intelligence OCR successful for {context}: {filename}")
                return ocr_result
            
            except Exception as e:
                logger.error(f"Azure Document Intelligence OCR failed for {context} {filename}: {str(e)}", exc_info=True)
                raise  # Re-raise to let caller handle fallback
        
        # No Brazil OCR configured
        else:
            logger.debug(f"No Brazil OCR configured (OCR_TECH={self.brazil_ocr})")
            return None
    
    async def extract_from_file(self, file_path: str) -> Dict[str, Any]:
        """
        Extract text from file path.
        
        Args:
            file_path: Path to document file
        
        Returns:
            Dictionary with extracted text and metadata:
            {
                "filename": "document.pdf",
                "file_type": "pdf",
                "total_pages": 5,
                "extracted_text": "...",
                "pages": [
                    {"page_number": 1, "page_content": "..."},
                    ...
                ],
                "extraction_method": "pdfplumber",
                "success": True
            }
        """
        # Read file bytes
        with open(file_path, 'rb') as f:
            file_bytes = f.read()
        
        filename = os.path.basename(file_path)
        return await self.extract_from_bytes(file_bytes, filename)
    
    async def extract_from_bytes(self, file_bytes: bytes, filename: str, s3_bucket: str = None, s3_key: str = None, use_markdown: bool = False) -> Dict[str, Any]:
        """
        Extract text from file bytes.
        
        Args:
            file_bytes: File content as bytes
            filename: Original filename
            use_markdown: If True, use pymupdf4llm for markdown extraction (used when gridList present)
        
        Returns:
            Dictionary with extracted text and metadata
        """
        file_ext = Path(filename).suffix.lower()
        
        try:
            if file_ext == '.pdf':
                return await self._extract_pdf(file_bytes, filename, s3_bucket=s3_bucket, s3_key=s3_key, use_markdown=use_markdown)
            elif file_ext == '.docx':
                return await self._extract_docx(file_bytes, filename)
            elif file_ext in ['.xlsx', '.xls']:
                return await self._extract_excel(file_bytes, filename)
            elif file_ext == '.txt':
                return await self._extract_txt(file_bytes, filename)
            elif file_ext in ['.jpg', '.jpeg', '.png', '.tiff', '.bmp']:
                return await self._extract_image(file_bytes, filename)
            else:
                raise ValueError(f"Unsupported file format: {file_ext}")
        
        except Exception as e:
            logger.error(f"Extraction failed for {filename}: {str(e)}")
            return {
                "filename": filename,
                "file_type": file_ext,
                "success": False,
                "error": str(e),
                "extracted_text": "",
                "total_pages": 0,
                "pages": []
            }
    
    async def _extract_pdf(self, file_bytes: bytes, filename: str, s3_bucket: str = None, s3_key: str = None, use_markdown: bool = False) -> Dict[str, Any]:
        """
        Extract text from PDF.
        - Default (use_markdown=False): pdfplumber plain text extraction.
        - Markdown mode (use_markdown=True): pymupdf4llm markdown extraction,
          used when gridList is present in the request payload (preserves tables and structure).
        Falls back to AWS Textract if text extraction yields minimal results.
        
        Args:
            file_bytes: PDF file bytes
            filename: Original filename
            use_markdown: Use pymupdf4llm instead of pdfplumber
        
        Returns:
            Extraction result dictionary
        """
        def sync_pdf_extract(pdf_bytes: bytes) -> Dict[str, Any]:
            """Synchronous PDF extraction (run in thread)."""
            import io

            if use_markdown:
                # pymupdf4llm: markdown extraction (preserves tables, headers, bold)
                # Used when gridList is present in the request payload
                import pymupdf  # fitz
                try:
                    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                    total_pages = len(doc)
                    pages_data = []

                    for page_num in range(total_pages):
                        page_markdown = pymupdf4llm.to_markdown(doc, pages=[page_num])
                        pages_data.append({
                            "page_number": page_num + 1,
                            "page_content": page_markdown.strip()
                        })

                    doc.close()
                    all_text = "\n\n".join(p["page_content"] for p in pages_data)

                    return {
                        "filename": filename,
                        "file_type": "pdf",
                        "total_pages": total_pages,
                        "pages": pages_data,
                        "extracted_text": all_text,
                        "extraction_method": "pymupdf4llm",
                        "success": True
                    }

                except Exception as e:
                    logger.error(f"pymupdf4llm extraction failed: {str(e)}")
                    raise

            else:
                # pdfplumber: plain text extraction (default)
                try:
                    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                        pages_data = []

                        for i, page in enumerate(pdf.pages, start=1):
                            page_text = page.extract_text() or ""
                            pages_data.append({
                                "page_number": i,
                                "page_content": page_text.strip()
                            })

                        all_text = "\n".join(p["page_content"] for p in pages_data)

                        return {
                            "filename": filename,
                            "file_type": "pdf",
                            "total_pages": len(pages_data),
                            "pages": pages_data,
                            "extracted_text": all_text,
                            "extraction_method": "pdfplumber",
                            "success": True
                        }

                except Exception as e:
                    logger.error(f"pdfplumber extraction failed: {str(e)}")
                    raise

          # Run PDF extraction in thread
        result = await asyncio.to_thread(sync_pdf_extract, file_bytes)

        logger.info(
            "[_extract_pdf] PDF text extraction completed",
            extra={
                "extraction_method": result.get("extraction_method"),
                "total_pages": result.get("total_pages"),
                "extracted_text_length": len(result.get("extracted_text", "")),
                "doc_filename": filename,
                "use_markdown": use_markdown
            }
        )

        # If pdfplumber found almost no text, try OCR fallback
        if len(result["extracted_text"].strip()) < self.MIN_TEXT_LENGTH and self.use_textract:
            logger.warning(
                f"Document appears to be scanned (text length: {len(result['extracted_text'].strip())}). "
                f"Attempting OCR fallback..."
            )
            
            # Try Brazil-specific OCR first
            try:
                ocr_result = await self._extract_with_ocr(
                    file_bytes, 
                    filename, 
                    context="scanned_pdf",
                    s3_bucket=s3_bucket,
                    s3_key=s3_key,
                    use_tables=use_markdown
                )
                if ocr_result:
                    return ocr_result
            except Exception as e:
                logger.warning(f"Brazil OCR failed for image {filename}: {str(e)}")
        
        # If pdfplumber extracted enough text, return original result
        return result

    async def _extract_docx(self, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Extract text from DOCX using python-docx.
        
        Args:
            file_bytes: DOCX file bytes
            filename: Original filename
        
        Returns:
            Extraction result dictionary
        """
        def sync_docx_extract(docx_bytes: bytes) -> Dict[str, Any]:
            """Synchronous DOCX extraction (run in thread)."""
            import io
            
            try:
                doc = docx.Document(io.BytesIO(docx_bytes))
                
                # Extract paragraphs
                paragraphs = []
                for para in doc.paragraphs:
                    text = para.text.strip()
                    if text:
                        paragraphs.append(text)
                
                # Extract tables
                tables_text = []
                for table in doc.tables:
                    for row in table.rows:
                        row_text = " | ".join(cell.text.strip() for cell in row.cells)
                        tables_text.append(row_text)
                
                # Combine all text
                all_text = "\n".join(paragraphs)
                if tables_text:
                    all_text += "\n\nTables:\n" + "\n".join(tables_text)
                
                return {
                    "filename": filename,
                    "file_type": "docx",
                    "total_pages": 1,  # DOCX doesn't have traditional pages
                    "pages": [
                        {
                            "page_number": 1,
                            "page_content": all_text
                        }
                    ],
                    "extracted_text": all_text,
                    "extraction_method": "python-docx",
                    "success": True
                }
            
            except Exception as e:
                logger.error(f"python-docx extraction failed: {str(e)}")
                raise
        
        return await asyncio.to_thread(sync_docx_extract, file_bytes)
    
    async def _extract_excel(self, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Extract text from Excel using openpyxl.
        
        Args:
            file_bytes: Excel file bytes
            filename: Original filename
        
        Returns:
            Extraction result dictionary
        """
        def sync_excel_extract(excel_bytes: bytes) -> Dict[str, Any]:
            """Synchronous Excel extraction (run in thread)."""
            import io
            
            try:
                workbook = openpyxl.load_workbook(io.BytesIO(excel_bytes))
                
                sheets_text = []
                
                for sheet_name in workbook.sheetnames:
                    sheet = workbook[sheet_name]
                    sheet_text = f"Sheet: {sheet_name}\n"
                    
                    for row in sheet.iter_rows(values_only=True):
                        row_text = " | ".join(str(cell) if cell is not None else "" for cell in row)
                        if row_text.strip():
                            sheet_text += row_text + "\n"
                    
                    sheets_text.append(sheet_text)
                
                all_text = "\n\n".join(sheets_text)
                
                return {
                    "filename": filename,
                    "file_type": "xlsx",
                    "total_pages": len(workbook.sheetnames),
                    "pages": [
                        {
                            "page_number": i + 1,
                            "page_content": text
                        }
                        for i, text in enumerate(sheets_text)
                    ],
                    "extracted_text": all_text,
                    "extraction_method": "openpyxl",
                    "success": True
                }
            
            except Exception as e:
                logger.error(f"openpyxl extraction failed: {str(e)}")
                raise
        
        return await asyncio.to_thread(sync_excel_extract, file_bytes)
    
    async def _extract_txt(self, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Extract text from TXT file.
        
        Args:
            file_bytes: TXT file bytes
            filename: Original filename
        
        Returns:
            Extraction result dictionary
        """
        try:
            # Try multiple encodings
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            
            text = None
            for encoding in encodings:
                try:
                    text = file_bytes.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            
            if text is None:
                raise ValueError("Could not decode text file with any known encoding")
            
            return {
                "filename": filename,
                "file_type": "txt",
                "total_pages": 1,
                "pages": [
                    {
                        "page_number": 1,
                        "page_content": text
                    }
                ],                "extracted_text": text,
                "extraction_method": "text_decode",
                "success": True
            }
        
        except Exception as e:
            logger.error(f"TXT extraction failed: {str(e)}")
            raise
    
    async def _extract_image(self, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Extract text from an image file.

        If OCR_TECH is set to AWS or AZURE, use the Brazil-specific OCR services.
        Otherwise, fall back to the existing Textract-based logic.
        """
        
        # Try Brazil-specific OCR first
        try:
            ocr_result = await self._extract_with_ocr(
                file_bytes, 
                filename, 
                context="image"
            )
            if ocr_result:
                return ocr_result
        except Exception as e:
            logger.warning(f"Brazil OCR failed for image {filename}: {str(e)}")
        
    