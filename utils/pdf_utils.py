from pathlib import Path

import numpy as np
from pdf2image import convert_from_path
from PIL import Image

from utils.image_utils import ndarray_to_pil


def pdf_to_images(pdf_path: str | Path, dpi: int = 150) -> list[np.ndarray]:
    """
    Convert each page of a PDF to a numpy BGR image (OpenCV format).

    dpi=150 keeps page images small enough to avoid Qwen2-VL OOM on T4.
    Raise to 200 only if YOLO misses regions on low-quality scans.
    """
    import cv2

    pil_pages: list[Image.Image] = convert_from_path(str(pdf_path), dpi=dpi)
    pages = []
    for page in pil_pages:
        arr = np.array(page.convert("RGB"))
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        pages.append(bgr)
    return pages


def is_pdf(path: str | Path) -> bool:
    return Path(path).suffix.lower() == ".pdf"
