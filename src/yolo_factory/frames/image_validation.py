"""Validate uploaded image bytes before storing them."""

from io import BytesIO
from pathlib import Path
import warnings

from PIL import Image


MAX_IMAGE_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP", ".webp": "WEBP"}


def image_validation_error(filename: str, content: bytes) -> str | None:
    extension = Path(filename).suffix.lower()
    if extension not in FORMATS:
        return "不支持此图片格式"
    if not content:
        return "文件为空"
    if len(content) > MAX_IMAGE_BYTES:
        return "文件超过 50 MB 上限"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as image:
                if image.format != FORMATS[extension]:
                    return "图片实际格式与文件扩展名不一致"
                width, height = image.size
                if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                    return "图片像素超过安全上限（2000 万像素）"
                image.verify()
            # verify() checks the container; load() also detects truncated pixel data.
            with Image.open(BytesIO(content)) as image:
                image.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return "图片像素超过安全上限（2000 万像素）"
    except Exception:  # noqa: BLE001 - malformed files must not abort their batch
        return "图片损坏、截断或无法解码"
    return None
