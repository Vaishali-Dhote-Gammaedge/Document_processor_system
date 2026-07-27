import os
import asyncio
import io
from typing import Dict, Any, Optional, Tuple

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.aio import DocumentIntelligenceClient as _AsyncDIClient
from azure.identity import ClientSecretCredential
from azure.identity.aio import ClientSecretCredential as _AsyncClientSecretCredential
from azure.core.pipeline.transport import AioHttpTransport
from PIL import Image, UnidentifiedImageError
from services.image_processing import quality_gate_enhance_image

from aws_lambda_powertools import Logger
logger = Logger(service="event-processor-v3-langgraph")

class AzureDocumentIntelligenceOCR:
    """
    Azure Document Intelligence OCR service for Brazil documents.
    Uses DefaultAzureCredential and the prebuilt-layout model.
    """

    def __init__(self):
        
        # logger.info(f"SSL_CERT_FILE: {os.environ.get('SSL_CERT_FILE')}")
        # logger.info(f"SSL_CERT_PATH: {os.environ.get('SSL_CERT_PATH')}")
        
        self.endpoint = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT")
        if not self.endpoint:
            logger.error("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT is not set")
            raise ValueError("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT is not set")

        # Uses dedicated OCR service principal credentials
        credential = ClientSecretCredential(
            tenant_id=os.getenv("AZURE_TENANT_ID"),
            client_id=os.getenv("AZURE_OCR_CLIENT_ID"),
            client_secret=os.getenv("AZURE_OCR_CLIENT_SECRET")
        )
        self.client = DocumentIntelligenceClient(self.endpoint, credential)

        # Allow overriding model ID via env, default to prebuilt-layout
        self.model_id = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_MODEL_ID", "prebuilt-layout")
        self.max_side = int(os.getenv("AZURE_OCR_MAX_SIDE", "9900"))
        self.min_side = int(os.getenv("AZURE_OCR_MIN_SIDE", "50"))
        self.quality_threshold = float(os.getenv("IMG_QUALITY_THRESHOLD", "0.5"))
        self.laplacian_reference = float(os.getenv("IMG_QUALITY_LAPLACIAN_REF", "100.0"))

        logger.info("AzureDocumentIntelligenceOCR initialized")

    def _build_linewise_content(self, result: Any) -> str:
        """Build newline-preserving text from page lines for downstream PII detection."""
        page_chunks = []
        for page in (getattr(result, "pages", None) or []):
            lines = []
            for line in (getattr(page, "lines", None) or []):
                text = (getattr(line, "content", "") or "").strip()
                if text:
                    lines.append(text)
            if lines:
                page_chunks.append("\n".join(lines))

        return "\n\n".join(page_chunks).strip()

    def _normalize_image_for_azure_ocr(self, image: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """Resize image to Azure-safe dimensions while preserving aspect ratio."""
        original_size = image.size
        width, height = original_size

        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions for OCR: {original_size}")

        ratio = 1.0
        largest_side = max(width, height)
        smallest_side = min(width, height)

        if largest_side > self.max_side:
            ratio = min(ratio, self.max_side / float(largest_side))

        if smallest_side < self.min_side:
            ratio = max(ratio, self.min_side / float(smallest_side))

        if ratio == 1.0:
            return image, {
                "resized": False,
                "original_size": original_size,
                "new_size": original_size
            }

        new_width = max(1, int(round(width * ratio)))
        new_height = max(1, int(round(height * ratio)))
        resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        return resized, {
            "resized": True,
            "original_size": original_size,
            "new_size": resized.size
        }

    def _normalize_image_bytes_for_azure_ocr(self, file_bytes: bytes, filename: str) -> Tuple[bytes, Dict[str, Any]]:
        """Normalize image bytes when payload is an image; return original bytes for non-images."""
        try:
            image = Image.open(io.BytesIO(file_bytes))
            image.load()
            source_format = (image.format or "PNG").upper()

            normalized_image, resize_meta = self._normalize_image_for_azure_ocr(image)
            if not resize_meta["resized"]:
                return file_bytes, {
                    **resize_meta,
                    "normalized": False,
                    "filename": filename
                }

            save_format = "JPEG" if source_format == "JPG" else source_format
            if save_format not in {"JPEG", "PNG", "BMP", "TIFF"}:
                save_format = "PNG"

            if save_format == "JPEG" and normalized_image.mode in ("RGBA", "P", "LA"):
                normalized_image = normalized_image.convert("RGB")

            buffer = io.BytesIO()
            normalized_image.save(buffer, format=save_format)

            return buffer.getvalue(), {
                **resize_meta,
                "normalized": True,
                "filename": filename,
                "source_format": source_format,
                "output_format": save_format
            }
        except (UnidentifiedImageError, OSError, ValueError):
            # Non-image payloads (for example PDFs) are passed through as-is.
            return file_bytes, {
                "resized": False,
                "normalized": False,
                "filename": filename,
                "reason": "non_image_payload"
            }

    def _enhance_image_bytes_after_normalization(self, image_bytes: bytes, filename: str,document_id:Optional[str] = None) -> Tuple[bytes, Dict[str, Any]]:
        """Apply binary quality-gated enhancement to image payloads after resize normalization."""
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image.load()
            source_format = (image.format or "PNG").upper()

            enhanced_image, quality_meta = quality_gate_enhance_image(
                image=image,
                threshold=self.quality_threshold,
                laplacian_reference=self.laplacian_reference,
                context="azure_ocr_preprocess",
                document_id=document_id,
            )

            if not quality_meta.get("enhanced"):
                return image_bytes, {
                    "enhanced": False,
                    "filename": filename,
                    "source_format": source_format,
                    **quality_meta,
                }

            save_format = "JPEG" if source_format == "JPG" else source_format
            if save_format not in {"JPEG", "PNG", "BMP", "TIFF"}:
                save_format = "PNG"

            if save_format == "JPEG" and enhanced_image.mode in ("RGBA", "P", "LA"):
                enhanced_image = enhanced_image.convert("RGB")

            buffer = io.BytesIO()
            enhanced_image.save(buffer, format=save_format)

            return buffer.getvalue(), {
                "enhanced": True,
                "filename": filename,
                "source_format": source_format,
                "output_format": save_format,
                **quality_meta,
            }
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return image_bytes, {
                "enhanced": False,
                "filename": filename,
                "reason": f"quality_gate_skipped: {type(exc).__name__}",
            }

    async def extract_from_bytes(self, file_bytes: bytes, filename: str, use_tables: bool = False, apply_quality_gate: bool = True) -> Dict[str, Any]:
        """
        Extract text from document bytes using Azure Document Intelligence.

        When use_tables=True (gridList present), tables in result.tables are
        reconstructed as markdown (| col | col |) per page so the LLM can
        parse grid rows reliably. Plain text lines are preserved as-is.

        When apply_quality_gate=False (angle probe calls), enhancement is skipped
        to avoid processing the image twice.
        """
        logger.info(f"Starting Azure Document Intelligence extraction for file: {filename}, use_tables: {use_tables}")

        normalized_bytes, normalization_meta = self._normalize_image_bytes_for_azure_ocr(file_bytes, filename)

        if apply_quality_gate:
            preprocessed_bytes, preprocess_meta = self._enhance_image_bytes_after_normalization(normalized_bytes, filename, document_id=filename)
        else:
            preprocessed_bytes = normalized_bytes
            preprocess_meta = {"enhanced": False, "reason": "quality_gate_skipped_for_angle_probe"}

        if normalization_meta.get("resized"):
            logger.info("Normalized image dimensions for Azure OCR", extra={
                "file_name": filename,
                "original_size": normalization_meta.get("original_size"),
                "new_size": normalization_meta.get("new_size"),
                "max_side": self.max_side,
                "min_side": self.min_side,
                "output_format": normalization_meta.get("output_format")
            })
        else:
            logger.info("Image within Azure OCR dimension limits, no resize needed", extra={
                "file_name": filename,
                "original_size": normalization_meta.get("original_size"),
                "max_side": self.max_side,
                "min_side": self.min_side,
                "reason": normalization_meta.get("reason", "within_limits")
            })

        if apply_quality_gate:
            logger.info("Applied quality gate before Azure OCR", extra={
                "file_name": filename,
                "quality_score": preprocess_meta.get("quality_score"),
                "laplacian_variance": preprocess_meta.get("laplacian_variance"),
                "threshold": preprocess_meta.get("threshold"),
                "enhanced": preprocess_meta.get("enhanced", False),
                "reason": preprocess_meta.get("reason")
            })

        # Run sync SDK calls in a thread to avoid blocking the asyncio event loop
        try:
            if use_tables:
                # When gridList is present: request markdown output so Azure natively
                # formats tables as | col | col | — no manual cell reconstruction needed
                poller = await asyncio.to_thread(
                    self.client.begin_analyze_document,
                    self.model_id,
                    body=preprocessed_bytes,
                    content_type="application/octet-stream",
                    output_content_format="markdown"
                )
            else:
                poller = await asyncio.to_thread(
                    self.client.begin_analyze_document,
                    self.model_id,
                    body=preprocessed_bytes,
                    content_type="application/octet-stream"
                )
            logger.debug("Azure Document Intelligence poller started successfully")
            result = await asyncio.to_thread(poller.result)
            logger.debug("Azure Document Intelligence poller result obtained")
        except Exception as e:
            logger.error(f"Azure Document Intelligence extraction failed for {filename}: {e}")
            raise

        # Infer basic file type from extension for consistency
        ext = filename.lower().split(".")[-1] if "." in filename else ""
        file_type = "pdf" if ext in ("pdf", "tiff") else "image"

        az_pages = getattr(result, "pages", None) or []
        total_pages = len(az_pages) if az_pages else 1

        if not use_tables:
            # Keep the original response shape unchanged for existing flows, and include the current page angle for orientation workflows.
            # Prefer linewise content when available because it preserves form structure
            # (labels + values on separate lines), which improves PII detection quality.
            linewise_content = self._build_linewise_content(result)
            content = linewise_content or (result.content or "")
            page_angle = getattr(az_pages[0], "angle", 0) if az_pages else 0
            if az_pages or content:
                pages = [{
                    "page_number": 1,
                    "page_content": content,
                    "angle": page_angle or 0
                }]
            else:
                pages = []

            logger.info(f"Before Extraction complete for {filename}, printing the raw result", extra={"result": result, "model_id": self.model_id, "file_type": file_type, "linewise_content": linewise_content})
            logger.info("Final extracted text from Azure OCR", extra={
                "file_name": filename,
                "extraction_method": "azure_document_intelligence",
                "extracted_text": content,
                "extracted_text_length": len(content)
            })
            logger.info(f"Extraction complete for {filename}: {total_pages} page(s), file_type: {file_type}")
            return {
                "filename": filename,
                "file_type": file_type,
                "total_pages": total_pages,
                "pages": pages,
                "extracted_text": content,
                "extraction_method": "azure_document_intelligence",
                "success": True
            }

        # Table-aware path: Azure returned result.content as native markdown
        # (tables already formatted as | col | col | by Azure DI)
        markdown_content = result.content or ""
        page_angle = getattr(az_pages[0], "angle", 0) if az_pages else 0
        if az_pages or markdown_content:
            pages = [{
                "page_number": 1,
                "page_content": markdown_content,
                "angle": page_angle or 0
            }]
        else:
            pages = []
        logger.info("Final extracted text from Azure OCR", extra={
            "file_name": filename,
            "extraction_method": "azure_document_intelligence_markdown",
            "extracted_text": markdown_content,
            "extracted_text_length": len(markdown_content)
        })
        logger.info(f"Extraction with markdown tables complete for {filename}: {total_pages} page(s), content_length: {len(markdown_content)}")
        return {
            "filename": filename,
            "file_type": file_type,
            "total_pages": total_pages,
            "pages": pages,
            "extracted_text": markdown_content,
            "extraction_method": "azure_document_intelligence_markdown",
            "success": True
        }

    async def extract_with_polygons_from_bytes(self, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Extract text AND per-word/per-line polygon coordinates from document bytes.

        Used exclusively by the generic image flow (node1_ocr_extraction) where polygon
        coordinates are required for PII masking. Returns polygons normalized to 0.0–1.0
        (same coordinate space as AWS Textract) by dividing Azure DI page-unit coords by
        page.width / page.height.

        Output structure matches the Textract-based page_data format expected by node3 and node4:
        {
            "pages": [
                {
                    "page_number": int,
                    "width": float,
                    "height": float,
                    "unit": "normalized",
                    "words": [{"content": str, "polygon": [x1,y1,...], "confidence": float, "span": None}],
                    "lines": [{"content": str, "polygon": [x1,y1,...], "spans": []}]
                }
            ],
            "full_text": str
        }
        """
        logger.info(f"[extract_with_polygons_from_bytes] Starting polygon-aware extraction for: {filename}")

        normalized_bytes, normalization_meta = self._normalize_image_bytes_for_azure_ocr(file_bytes, filename)
        if normalization_meta.get("resized"):
            logger.info("[extract_with_polygons_from_bytes] Normalized image dimensions for Azure OCR", extra={
                "file_name": filename,
                "original_size": normalization_meta.get("original_size"),
                "new_size": normalization_meta.get("new_size"),
                "max_side": self.max_side,
                "min_side": self.min_side,
                "output_format": normalization_meta.get("output_format")
            })
        else:
            logger.info("[extract_with_polygons_from_bytes] Image within Azure OCR dimension limits, no resize needed", extra={
                "file_name": filename,
                "original_size": normalization_meta.get("original_size"),
                "max_side": self.max_side,
                "min_side": self.min_side,
                "reason": normalization_meta.get("reason", "within_limits")
            })

        # Use the async Azure DI client so concurrent calls (from asyncio.gather) each get
        # their own aiohttp session — avoids the shared non-thread-safe requests.Session
        # that serialized parallel requests through the sync client.
        # SSL verification is disabled to work around corporate proxy / Lambda cert issues.
        try:
            ssl_verify = os.getenv("AZURE_SSL_VERIFY", "false").lower() != "false"
            transport = AioHttpTransport(connection_verify=ssl_verify)
            async_credential = _AsyncClientSecretCredential(
                tenant_id=os.getenv("AZURE_TENANT_ID"),
                client_id=os.getenv("AZURE_OCR_CLIENT_ID"),
                client_secret=os.getenv("AZURE_OCR_CLIENT_SECRET"),
                connection_verify=ssl_verify
            )
            async with _AsyncDIClient(
                self.endpoint,
                async_credential,
                transport=transport
            ) as async_client:
                poller = await async_client.begin_analyze_document(
                    self.model_id,
                    body=normalized_bytes,
                    content_type="application/octet-stream"
                )
                result = await poller.result()
        except Exception as e:
            logger.error(f"[extract_with_polygons_from_bytes] Azure DI extraction failed for {filename}: {e}")
            raise

        pages = []

        for az_page in (result.pages or []):
            page_number = az_page.page_number
            page_width = az_page.width or 1.0
            page_height = az_page.height or 1.0

            def normalize_polygon(polygon_points) -> list:
                """Convert Azure DI polygon (list of CurrencyValue-like objects with x/y) to
                flat normalized [x1,y1,x2,y2,...] list in 0.0-1.0 range."""
                if not polygon_points:
                    return []
                coords = []
                for pt in polygon_points:
                    # Azure DI SDK returns polygon as a flat list of floats [x0,y0,x1,y1,...]
                    # depending on SDK version it can be a list or object
                    if isinstance(pt, (int, float)):
                        # flat list — will be handled below
                        coords.append(pt)
                    else:
                        coords.extend([pt.x / page_width, pt.y / page_height])
                # If SDK returned flat list (alternate SDK versions), normalize pairs
                if coords and isinstance(polygon_points[0], (int, float)):
                    normalized = []
                    for i in range(0, len(coords), 2):
                        normalized.append(coords[i] / page_width)
                        if i + 1 < len(coords):
                            normalized.append(coords[i + 1] / page_height)
                    return normalized
                return coords

            words = []
            for word in (az_page.words or []):
                norm_polygon = normalize_polygon(word.polygon)
                words.append({
                    "content": word.content or "",
                    "polygon": norm_polygon,
                    "confidence": getattr(word, "confidence", None),
                    "span": None
                })

            lines = []
            for line in (az_page.lines or []):
                line_text = line.content or ""
                norm_polygon = normalize_polygon(line.polygon)
                lines.append({
                    "content": line_text,
                    "polygon": norm_polygon,
                    "spans": []
                })
                pass  # polygon lines stored above; full_text built below

            page_angle = getattr(az_page, "angle", 0) or 0

            pages.append({
                "page_number": page_number,
                "width": page_width,
                "height": page_height,
                "unit": "normalized",
                "words": words,
                "lines": lines,
                "angle": page_angle
            })

            logger.info(f"[extract_with_polygons_from_bytes] Page {page_number}: "
                        f"{len(words)} words, {len(lines)} lines, angle={page_angle}")

        # Use linewise content (same as extract_from_bytes) so page structure is preserved
        # with \n\n between pages, giving PII regexes clear label/value separation.
        full_text = self._build_linewise_content(result)
        logger.info(f"[extract_with_polygons_from_bytes] Complete: {len(pages)} page(s), "
                    f"{len(full_text)} chars for {filename}")

        return {
            "pages": pages,
            "full_text": full_text
        }