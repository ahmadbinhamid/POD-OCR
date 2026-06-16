import logging
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from config.settings import CLASS_NAMES, DETECTION_CONF, DETECTION_IOU, DETECTION_IMGSZ
from utils.image_utils import crop_region

log = logging.getLogger(__name__)


class RegionDetector:

    def __init__(
        self,
        weights_path: str,
        conf: float = DETECTION_CONF,
        iou: float = DETECTION_IOU,
        imgsz: int = DETECTION_IMGSZ,
        device: str = "cuda",
    ):
        if not Path(weights_path).exists():
            raise FileNotFoundError(
                f"YOLO weights not found at: {weights_path}\n"
                "Run training/train.ipynb on Colab first, then download bol_detector.pt."
            )
        self.model = YOLO(weights_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        log.info("RegionDetector loaded: %s (conf=%.2f, device=%s)", weights_path, conf, device)

    def detect(self, image: np.ndarray) -> tuple[bool, dict[str, np.ndarray | None]]:
        h, w = image.shape[:2]
        log.info("YOLO detect — image size: %dx%d", w, h)

        results = self.model.predict(
            source=image,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        crops: dict[str, np.ndarray | None] = {name: None for name in CLASS_NAMES.values()}

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            log.warning("YOLO → 0 detections — page will be skipped")
            return False, crops

        boxes = results[0].boxes
        log.info("YOLO → %d box(es) detected", len(boxes))

        for box in boxes:
            class_id = int(box.cls[0])
            conf_score = float(box.conf[0])
            class_name = CLASS_NAMES.get(class_id)
            if class_name is None:
                log.warning("Unknown class_id %d — skipping", class_id)
                continue

            if crops[class_name] is not None:
                log.debug("Duplicate detection for %s (conf=%.3f) — keeping first", class_name, conf_score)
                continue

            bbox = [int(v) for v in box.xyxy[0].tolist()]
            crops[class_name] = crop_region(image, bbox)
            log.info("  ✔ %-15s conf=%.3f  bbox=%s  crop=%dx%d",
                     class_name, conf_score, bbox,
                     crops[class_name].shape[1], crops[class_name].shape[0])

        missing = [k for k, v in crops.items() if v is None]
        if missing:
            log.warning("Regions NOT detected: %s", missing)

        is_bol_page = any(v is not None for v in crops.values())
        return is_bol_page, crops
