"""Central place for paths and model settings. Change things here, not in the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
CATALOGUE = DATA / "catalogue"
OUTPUTS = ROOT / "outputs"

# Dataset locations
KAGGLE_50 = RAW / "kaggle_50_car_parts"   # download manually from Kaggle, unzip here
CROPS = PROCESSED / "crops"               # created by scripts/02_yolo_detect_crop.py

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Models (match these to the existing project's code if it uses different variants)
YOLO_BASE = "yolov8n-seg.pt"              # starting weights for fine-tuning
CLIP_MODEL = "ViT-B-32-quickgelu"
CLIP_PRETRAINED = "openai"
TEXT_MODEL = "BAAI/bge-m3"
OCR_LANG = "en"
OCR_MIN_CONF = 0.60                       # OCR lines below this are ignored, not trusted


def ensure_dirs():
    for d in (RAW, PROCESSED, CATALOGUE, OUTPUTS):
        d.mkdir(parents=True, exist_ok=True)
