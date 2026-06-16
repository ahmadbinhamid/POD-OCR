import logging
import re

import easyocr
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from prompts.prompts import BOL_FALLBACK_PROMPT, STAMP_PROMPT, TABLE_PROMPT
from utils.image_utils import enhance_for_ocr, ndarray_to_pil
from utils.validators import safe_json_parse

log = logging.getLogger(__name__)


class TextExtractor:
    """
    - EasyOCR  → BOL number (printed, fast)
    - Qwen2-VL → stamp area (handwritten) + table (structured)
    """

    def __init__(self, qwen_model_id: str, device: str = "cuda"):
        self.device = device
        self._ocr_reader: easyocr.Reader | None = None
        self._vlm_model: Qwen2VLForConditionalGeneration | None = None
        self._vlm_processor: AutoProcessor | None = None
        self._qwen_model_id = qwen_model_id

    # ── Lazy loaders ──────────────────────────────────────────────────────────

    def _get_ocr(self) -> easyocr.Reader:
        if self._ocr_reader is None:
            log.info("Loading EasyOCR (gpu=%s)...", self.device == "cuda")
            self._ocr_reader = easyocr.Reader(["en"], gpu=(self.device == "cuda"))
        return self._ocr_reader

    def _get_vlm(self) -> tuple:
        if self._vlm_model is None:
            log.info("Loading VLM: %s on device=%s", self._qwen_model_id, self.device)
            if self.device == "cuda":
                needs_quantization = "2b" not in self._qwen_model_id.lower()
                if needs_quantization:
                    log.info("Applying 4-bit NF4 quantization (7B+ model)")
                    from transformers import BitsAndBytesConfig
                    bnb_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                    )
                    self._vlm_model = Qwen2VLForConditionalGeneration.from_pretrained(
                        self._qwen_model_id,
                        quantization_config=bnb_config,
                        device_map="auto",
                    )
                else:
                    log.info("Loading 2B in bfloat16 (no quantization needed)")
                    self._vlm_model = Qwen2VLForConditionalGeneration.from_pretrained(
                        self._qwen_model_id,
                        torch_dtype=torch.bfloat16,
                        device_map="auto",
                    )
            elif self.device == "mps":
                log.info("Loading for Apple Silicon (float16 + MPS)")
                self._vlm_model = Qwen2VLForConditionalGeneration.from_pretrained(
                    self._qwen_model_id,
                    torch_dtype=torch.float16,
                    device_map="cpu",
                ).to("mps")
            else:
                self._vlm_model = Qwen2VLForConditionalGeneration.from_pretrained(
                    self._qwen_model_id,
                    torch_dtype=torch.float32,
                    device_map="auto",
                )

            self._vlm_processor = AutoProcessor.from_pretrained(
                self._qwen_model_id,
                min_pixels=64 * 28 * 28,
                max_pixels=256 * 28 * 28,
            )
            log.info("VLM ready (max_pixels=%d)", 256 * 28 * 28)

        return self._vlm_model, self._vlm_processor

    # ── Public extraction methods ─────────────────────────────────────────────

    def extract_bol_number(self, crop: np.ndarray | None) -> str | None:
        if crop is None:
            log.warning("extract_bol_number: crop is None — YOLO missed bol_region")
            return None

        log.info("EasyOCR on bol_region crop (%dx%d)", crop.shape[1], crop.shape[0])
        enhanced = enhance_for_ocr(crop)
        reader = self._get_ocr()
        results = reader.readtext(enhanced, detail=0, paragraph=True)
        full_text = " ".join(results)
        log.debug("EasyOCR raw text: %r", full_text)

        match = re.search(r"\b(\d{6,12})\b", full_text)
        bol = match.group(1) if match else None
        log.info("BOL number extracted: %s", bol)
        return bol

    def extract_stamp_data(self, crop: np.ndarray | None) -> dict:
        default = {
            "stamp_exists": False,
            "date": None,
            "received_qty": None,
            "short": None,
            "damage": None,
            "over": None,
        }
        if crop is None:
            log.warning("extract_stamp_data: crop is None — YOLO missed stamp_region")
            return default

        log.info("VLM on stamp_region crop (%dx%d)", crop.shape[1], crop.shape[0])
        raw = self._run_vlm(ndarray_to_pil(crop), STAMP_PROMPT)
        log.info("VLM stamp raw response: %s", raw)

        parsed = safe_json_parse(raw)
        log.info("VLM stamp parsed: %s", parsed)

        result = {**default, **parsed}
        log.info("Stamp final: stamp_exists=%s date=%s received_qty=%s short=%s over=%s damage=%s",
                 result["stamp_exists"], result["date"], result["received_qty"],
                 result["short"], result["over"], result["damage"])
        return result

    def extract_table_data(self, crop: np.ndarray | None) -> dict:
        default = {"issued_qty": None}
        if crop is None:
            log.warning("extract_table_data: crop is None — YOLO missed table_region")
            return default

        log.info("VLM on table_region crop (%dx%d)", crop.shape[1], crop.shape[0])
        raw = self._run_vlm(ndarray_to_pil(crop), TABLE_PROMPT)
        log.info("VLM table raw response: %s", raw)

        parsed = safe_json_parse(raw)
        log.info("VLM table parsed: %s", parsed)
        return {**default, **parsed}

    def extract_bol_number_fallback(self, full_image_pil: Image.Image) -> str | None:
        log.info("VLM fallback for BOL number on full image")
        raw = self._run_vlm(full_image_pil, BOL_FALLBACK_PROMPT)
        log.info("VLM BOL fallback raw: %s", raw)
        parsed = safe_json_parse(raw)
        return parsed.get("bol_number")

    # ── Internal VLM runner ───────────────────────────────────────────────────

    def _run_vlm(self, image: Image.Image, prompt: str) -> str:
        model, processor = self._get_vlm()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        text_input = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Pass PIL image directly to processor — process_vision_info silently
        # drops PIL images in some qwen-vl-utils versions causing garbage output.
        inputs = processor(
            text=[text_input],
            images=[image],
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        log.debug("VLM input tokens: %d", inputs.input_ids.shape[1])

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        return processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
