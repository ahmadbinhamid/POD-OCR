import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# ── Model paths ───────────────────────────────────────────────────────────────
YOLO_WEIGHTS = os.getenv(
    "YOLO_WEIGHTS",
    str(BASE_DIR / "models" / "weights" / "bol_detector.pt"),
)
QWEN_MODEL_ID = os.getenv("QWEN_MODEL_ID", "Qwen/Qwen2-VL-7B-Instruct")

# ── YOLO inference settings ───────────────────────────────────────────────────
DETECTION_CONF = float(os.getenv("DETECTION_CONF", "0.25"))
DETECTION_IOU = float(os.getenv("DETECTION_IOU", "0.45"))
DETECTION_IMGSZ = int(os.getenv("DETECTION_IMGSZ", "1280"))

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = os.getenv("DEVICE", "cuda")

# ── Class map — must match Roboflow export label order ────────────────────────
CLASS_NAMES = {
    0: "bol_region",
    1: "stamp_region",
    2: "table_region",
}

# ── Output ────────────────────────────────────────────────────────────────────
OUTPUT_DIR = BASE_DIR / "outputs" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
