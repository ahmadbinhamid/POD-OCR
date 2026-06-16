"""
POD-OCR  —  Bill of Lading structured data extractor

Accepts:
  - Image file  (jpg, png, tiff, …) → returns a single dict
  - PDF file    (single or multi-page) → returns a list of dicts, one per page

Usage:
    from main import process_bol
    result  = process_bol("bol.jpg")        # dict
    results = process_bol("shipment.pdf")   # list[dict]
"""

import json
import logging
import sys
from pathlib import Path

from config.settings import DEVICE, QWEN_MODEL_ID, YOLO_WEIGHTS
from pipeline.detector import RegionDetector
from pipeline.extractor import TextExtractor
from pipeline.parser import ResultParser
from utils.image_utils import load_image, ndarray_to_pil
from utils.pdf_utils import is_pdf, pdf_to_images

# ── Logging setup — call setup_logging() once at startup ──────────────────────
def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )

log = logging.getLogger(__name__)

_NULL_RESULT = {
    "bol_number": None,
    "stamp_exists": False,
    "date": None,
    "received_qty": None,
    "issued_qty": None,
    "over": None,
    "damage": None,
    "short": None,
}


class BOLProcessor:
    def __init__(
        self,
        yolo_weights: str = YOLO_WEIGHTS,
        qwen_model_id: str = QWEN_MODEL_ID,
        device: str = DEVICE,
    ):
        log.info("Initialising BOLProcessor (device=%s)", device)
        self.detector = RegionDetector(weights_path=yolo_weights, device=device)
        self.extractor = TextExtractor(qwen_model_id=qwen_model_id, device=device)
        self.parser = ResultParser()
        log.info("BOLProcessor ready")

    def process(self, file_path: str | Path) -> dict | list[dict]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")

        log.info("Processing: %s (%.1f KB)", path.name, path.stat().st_size / 1024)

        if is_pdf(path):
            return self._process_pdf(path)
        return self._process_image_array(load_image(path))

    def _process_pdf(self, pdf_path: Path) -> list[dict]:
        pages = pdf_to_images(pdf_path)
        log.info("PDF converted to %d page(s)", len(pages))
        results = []
        for page_num, page_image in enumerate(pages, start=1):
            log.info("─── Processing page %d/%d ───", page_num, len(pages))
            result = self._process_image_array(page_image)
            result["page"] = page_num
            result["is_bol"] = result["bol_number"] is not None or result["stamp_exists"]
            log.info("Page %d result: is_bol=%s  %s", page_num, result["is_bol"], result)
            results.append(result)
        return results

    def _process_image_array(self, image) -> dict:
        is_bol_page, crops = self.detector.detect(image)

        if not is_bol_page:
            log.warning("No BOL regions detected — returning null result")
            return dict(_NULL_RESULT)

        bol_number = self.extractor.extract_bol_number(crops["bol_region"])
        if bol_number is None:
            log.info("BOL number not found via EasyOCR — trying VLM fallback")
            bol_number = self.extractor.extract_bol_number_fallback(ndarray_to_pil(image))

        stamp_data = self.extractor.extract_stamp_data(crops["stamp_region"])
        table_data = self.extractor.extract_table_data(crops["table_region"])

        result = self.parser.parse(bol_number, stamp_data, table_data)
        log.info("Final result: %s", result)
        return result


def process_bol(file_path: str | Path) -> dict | list[dict]:
    processor = BOLProcessor()
    return processor.process(file_path)


if __name__ == "__main__":
    setup_logging("INFO")
    if len(sys.argv) < 2:
        print("Usage: python main.py <image_or_pdf_path>")
        sys.exit(1)
    result = process_bol(sys.argv[1])
    print(json.dumps(result, indent=2))
