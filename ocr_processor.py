"""
TruthLens OCR Processing Module.

Provides secure in-memory image validation, preprocessing, and text extraction
from news screenshots and images. Compatible with Windows Media OCR and
extensible to other OCR backends.
"""

import concurrent.futures
import io
import os
import re
from typing import Any, Callable, Dict, Optional, Tuple

from PIL import Image, ImageOps, UnidentifiedImageError

# Configure Pillow decompression bomb protection
# 50 megapixels is plenty for any legitimate news screenshot while protecting against bombs
Image.MAX_IMAGE_PIXELS = 50_000_000

# Constants
MAX_IMAGE_FILE_SIZE_BYTES: int = 5 * 1024 * 1024  # 5 MB
MAX_IMAGE_DIMENSION: int = 2048  # Maximum pixels along longest edge
ALLOWED_EXTENSIONS: set = {"png", "jpg", "jpeg"}
ALLOWED_PIL_FORMATS: set = {"PNG", "JPEG"}

# Engine availability flags
_WINDOWS_OCR_CHECKED: Optional[bool] = None
PYTESSERACT_AVAILABLE: bool = False

def is_windows_ocr_available() -> bool:
    """Check if Windows Media OCR runtime is available (lazily evaluated)."""
    global _WINDOWS_OCR_CHECKED
    if _WINDOWS_OCR_CHECKED is not None:
        return _WINDOWS_OCR_CHECKED
    try:
        import winrt.windows.globalization  # noqa: F401
        import winrt.windows.graphics.imaging  # noqa: F401
        import winrt.windows.media.ocr  # noqa: F401
        import winrt.windows.storage.streams  # noqa: F401
        _WINDOWS_OCR_CHECKED = True
    except (ImportError, AttributeError, Exception):
        _WINDOWS_OCR_CHECKED = False
    return _WINDOWS_OCR_CHECKED

try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False


# ============================================================================
# Custom Exception Hierarchy
# ============================================================================

class OCRError(Exception):
    """Base exception for all OCR and image processing errors."""
    pass


class ImageValidationError(OCRError):
    """Raised when an uploaded image fails validation."""
    pass


class ImageSizeError(ImageValidationError):
    """Raised when an image exceeds file size or decompression limits."""
    pass


class ImageCorruptedError(ImageValidationError):
    """Raised when an image file cannot be opened or verified by Pillow."""
    pass


class UnsupportedFormatError(ImageValidationError):
    """Raised when an unsupported image format or extension is provided."""
    pass


class OCREngineNotFoundError(OCRError):
    """Raised when no functional OCR engine is available on the system."""
    pass


class NoTextDetectedError(OCRError):
    """Raised when OCR completes but yields no readable text."""
    pass


# Global hook for test mock injection
_CUSTOM_OCR_BACKEND: Optional[Callable[[Image.Image], str]] = None


def set_custom_ocr_backend(backend_fn: Optional[Callable[[Image.Image], str]]) -> None:
    """
    Register a custom or mock OCR backend function for testing.
    Pass None to revert to standard engine detection.
    """
    global _CUSTOM_OCR_BACKEND
    _CUSTOM_OCR_BACKEND = backend_fn


def get_available_engines() -> list:
    """Return a list of available OCR engine names on this system."""
    engines = []
    if _CUSTOM_OCR_BACKEND is not None:
        engines.append("mock_custom")
    if is_windows_ocr_available():
        engines.append("windows_media_ocr")
    if PYTESSERACT_AVAILABLE:
        engines.append("pytesseract")
    return engines


# ============================================================================
# Image Validation and Preprocessing
# ============================================================================

def validate_image_extension(filename: Optional[str]) -> str:
    """
    Validate that the filename has an allowed image extension.

    Args:
        filename: Name of the file being uploaded (e.g., 'headline.png').

    Returns:
        Normalized lowercase extension without dot (e.g., 'png').

    Raises:
        UnsupportedFormatError: If the extension is missing or not allowed.
    """
    if not filename:
        raise UnsupportedFormatError(
            "Image filename is missing. Please provide a file with a .png, .jpg, or .jpeg extension."
        )

    _, ext = os.path.splitext(filename)
    clean_ext = ext.lstrip(".").lower()

    if not clean_ext or clean_ext not in ALLOWED_EXTENSIONS:
        allowed_list = ", ".join(f".{e}" for e in sorted(ALLOWED_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported file format '{ext}'. Allowed image extensions are: {allowed_list}."
        )

    return clean_ext


def validate_image_bytes(file_bytes: bytes, filename: Optional[str] = None) -> Image.Image:
    """
    Validate image file size, magic bytes, integrity, and decompression limits.
    All operations are performed strictly in memory.

    Args:
        file_bytes: Raw binary bytes of the uploaded image file.
        filename: Optional filename for extension checks.

    Returns:
        A verified, readable PIL.Image object in RGB mode.

    Raises:
        ImageSizeError: If file exceeds 5MB or decompression bomb thresholds.
        ImageValidationError: If file is empty.
        UnsupportedFormatError: If extension or internal format is disallowed.
        ImageCorruptedError: If file structure is damaged or unreadable.
    """
    if filename:
        validate_image_extension(filename)

    if not file_bytes:
        raise ImageValidationError("The uploaded image file is empty (0 bytes).")

    size_bytes = len(file_bytes)
    if size_bytes > MAX_IMAGE_FILE_SIZE_BYTES:
        size_mb = size_bytes / (1024 * 1024)
        raise ImageSizeError(
            f"Image file exceeds the 5.0 MB limit ({size_mb:.2f} MB). "
            "Please upload a smaller image."
        )

    # 1. Structural verification (magic bytes and block structure)
    try:
        verify_stream = io.BytesIO(file_bytes)
        img_verify = Image.open(verify_stream)
        detected_format = img_verify.format
        img_verify.verify()  # Verifies file integrity; leaves stream exhausted
    except Image.DecompressionBombError as e:
        raise ImageSizeError(
            f"Image exceeds safe pixel density limits (decompression bomb protection): {e}"
        ) from e
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        raise ImageCorruptedError(
            "The uploaded file is not a valid or readable image. "
            "Please ensure the file is an intact PNG, JPG, or JPEG image."
        ) from e

    if detected_format not in ALLOWED_PIL_FORMATS:
        raise UnsupportedFormatError(
            f"Image content format '{detected_format}' is not supported. "
            "Please upload a genuine PNG, JPG, or JPEG image."
        )

    # 2. Re-open for actual reading and dimension handling
    try:
        read_stream = io.BytesIO(file_bytes)
        img = Image.open(read_stream)
        img.load()  # Force load pixel data into memory
    except Exception as e:
        raise ImageCorruptedError(
            f"Failed to decode image data into memory: {e}"
        ) from e

    # Apply EXIF rotation if present so oriented screenshots are right-side-up
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    return img


def preprocess_image_dimensions(
    img: Image.Image,
    max_dimension: int = MAX_IMAGE_DIMENSION
) -> Tuple[Image.Image, Optional[str]]:
    """
    Ensure image dimensions do not exceed the max dimension along the longest edge.
    Downscales proportionally if necessary.

    Args:
        img: A loaded PIL Image.
        max_dimension: Maximum allowed width or height in pixels.

    Returns:
        Tuple of (processed_image, warning_message_or_None).
    """
    width, height = img.size
    longest_edge = max(width, height)

    if longest_edge > max_dimension:
        scale_factor = max_dimension / float(longest_edge)
        new_width = max(1, int(width * scale_factor))
        new_height = max(1, int(height * scale_factor))

        resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        warning_msg = (
            f"Image dimensions ({width}x{height}) exceeded {max_dimension}px and were "
            f"proportionally resized to {new_width}x{new_height} for optimal OCR performance."
        )
        return resized_img, warning_msg

    return img, None


def clean_extracted_ocr_text(raw_text: str) -> str:
    """
    Normalize and clean raw OCR output.
    Preserves paragraph breaks while collapsing erratic line noise and spaces.

    Args:
        raw_text: Raw string returned by the OCR engine.

    Returns:
        Cleaned, normalized text string.
    """
    if not raw_text:
        return ""

    # Replace carriage returns
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace runs of 3+ newlines with 2 newlines (paragraphs)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Clean erratic trailing/leading spaces on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    cleaned = "\n".join(lines).strip()
    return cleaned


# ============================================================================
# OCR Execution Backends
# ============================================================================

def _run_windows_media_ocr_sync(pil_img: Image.Image, lang_tag: str = "en-US") -> str:
    """
    Run native Windows 10/11 WinRT OCR synchronously in an isolated thread worker.

    Args:
        pil_img: PIL Image object.
        lang_tag: BCP-47 language tag (e.g. 'en-US').

    Returns:
        Recognized text string.
    """
    if not is_windows_ocr_available():
        raise OCREngineNotFoundError("Windows Media OCR packages are not installed.")

    import asyncio

    # Ensure RGBA mode for WinRT SoftwareBitmap
    rgba_img = pil_img.convert("RGBA")
    width, height = rgba_img.size
    img_bytes = rgba_img.tobytes()

    def _worker():
        import winrt.windows.globalization as winrt_glob
        import winrt.windows.graphics.imaging as winrt_imaging
        import winrt.windows.media.ocr as winrt_ocr
        import winrt.windows.storage.streams as winrt_streams

        writer = winrt_streams.DataWriter()
        writer.write_bytes(img_bytes)
        software_bitmap = winrt_imaging.SoftwareBitmap.create_copy_from_buffer(
            writer.detach_buffer(),
            winrt_imaging.BitmapPixelFormat.RGBA8,
            width,
            height,
        )

        lang = winrt_glob.Language(lang_tag)
        if winrt_ocr.OcrEngine.is_language_supported(lang):
            engine = winrt_ocr.OcrEngine.try_create_from_language(lang)
        else:
            engine = winrt_ocr.OcrEngine.try_create_from_user_profile_languages()

        if engine is None:
            raise OCRError("Windows Media OCR engine could not be initialized.")

        async def _async_recognize():
            return await engine.recognize_async(software_bitmap)

        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            ocr_result = loop.run_until_complete(_async_recognize())
            return ocr_result.text
        finally:
            loop.close()

    # Execute in dedicated thread pool with timeout
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_worker)
        try:
            return future.result(timeout=15.0)
        except concurrent.futures.TimeoutError as e:
            raise OCRError("Windows Media OCR timed out after 15 seconds.") from e


def _run_pytesseract_ocr(pil_img: Image.Image) -> str:
    """Run Tesseract OCR if installed and available."""
    if not PYTESSERACT_AVAILABLE:
        raise OCREngineNotFoundError("pytesseract is not installed.")
    try:
        return pytesseract.image_to_string(pil_img)
    except Exception as e:
        raise OCRError(f"Tesseract OCR failed: {e}") from e


def perform_ocr(pil_img: Image.Image, preferred_language: str = "en-US") -> Tuple[str, str]:
    """
    Perform OCR on a preprocessed PIL image using the best available engine.

    Returns:
        Tuple of (raw_text, engine_name_used).

    Raises:
        OCREngineNotFoundError: If no supported engine is found.
        OCRError: If OCR processing encounters an unrecoverable failure.
    """
    # 1. Check custom test mock first
    if _CUSTOM_OCR_BACKEND is not None:
        try:
            return _CUSTOM_OCR_BACKEND(pil_img), "mock_custom"
        except Exception as e:
            raise OCRError(f"Mock OCR backend failed: {e}") from e

    # 2. Windows Media OCR (primary on Windows 10/11)
    if is_windows_ocr_available():
        try:
            text = _run_windows_media_ocr_sync(pil_img, lang_tag=preferred_language)
            return text, "windows_media_ocr"
        except Exception as win_err:
            # If pytesseract is also present, attempt fallback
            if PYTESSERACT_AVAILABLE:
                try:
                    return _run_pytesseract_ocr(pil_img), "pytesseract"
                except Exception:
                    pass
            raise OCRError(f"Windows OCR extraction failed: {win_err}") from win_err

    # 3. Pytesseract
    if PYTESSERACT_AVAILABLE:
        try:
            text = _run_pytesseract_ocr(pil_img)
            return text, "pytesseract"
        except Exception as t_err:
            raise OCRError(f"Tesseract OCR extraction failed: {t_err}") from t_err

    raise OCREngineNotFoundError(
        "No supported OCR engine is available. On Windows, ensure 'winocr' is installed. "
        "Alternatively, install Tesseract OCR and 'pytesseract'."
    )


# ============================================================================
# Main Public Interface
# ============================================================================

def extract_text_from_image(
    file_bytes: bytes,
    filename: Optional[str] = None,
    preferred_language: str = "en-US",
) -> Dict[str, Any]:
    """
    High-level entry point for image-based news extraction.

    Accepts raw image bytes, performs memory-safe validation, dimension checks,
    runs OCR, cleans the resulting text, and returns a structured dictionary.

    Args:
        file_bytes: Binary bytes of uploaded image.
        filename: Optional filename (e.g. 'news_article.png') for extension check.
        preferred_language: Language code hint (default 'en-US').

    Returns:
        Dict with keys:
            - success: bool
            - text: str (extracted and cleaned article text)
            - word_count: int
            - engine: str (engine name used)
            - original_dimensions: tuple (width, height)
            - processed_dimensions: tuple (width, height)
            - file_size_bytes: int
            - file_size_kb: float
            - warning: str or None
            - error: str or None
    """
    size_bytes = len(file_bytes) if file_bytes else 0
    size_kb = round(size_bytes / 1024.0, 2)

    result_template: Dict[str, Any] = {
        "success": False,
        "text": "",
        "word_count": 0,
        "engine": None,
        "original_dimensions": None,
        "processed_dimensions": None,
        "file_size_bytes": size_bytes,
        "file_size_kb": size_kb,
        "warning": None,
        "error": None,
    }

    try:
        # Step 1: Validate format, size, and integrity in memory
        validated_img = validate_image_bytes(file_bytes, filename=filename)
        orig_dims = validated_img.size
        result_template["original_dimensions"] = orig_dims

        # Step 2: Check and preprocess dimensions (max 2048px)
        processed_img, resize_warning = preprocess_image_dimensions(validated_img)
        result_template["processed_dimensions"] = processed_img.size
        result_template["warning"] = resize_warning

        # Step 3: Run OCR
        raw_text, engine_used = perform_ocr(processed_img, preferred_language=preferred_language)
        result_template["engine"] = engine_used

        # Step 4: Clean and normalize text
        cleaned_text = clean_extracted_ocr_text(raw_text)
        result_template["text"] = cleaned_text

        words = cleaned_text.split()
        word_count = len(words)
        result_template["word_count"] = word_count

        if word_count == 0:
            result_template["error"] = (
                "No readable text was detected in the image. Please ensure the image "
                "contains legible text and is not blurry, dark, or blank."
            )
            result_template["success"] = False
            return result_template

        result_template["success"] = True
        return result_template

    except OCRError as ocr_err:
        result_template["error"] = str(ocr_err)
        result_template["success"] = False
        return result_template
    except Exception as unexpected_err:
        result_template["error"] = f"Unexpected error during image processing: {unexpected_err}"
        result_template["success"] = False
        return result_template
