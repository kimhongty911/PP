"""Central place for paths and model settings. Change things here, not in the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # the project folder: code/, data/, outputs/, webapp/ ...
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
CATALOGUE = DATA / "catalogue"
OUTPUTS = ROOT / "outputs"

# Dataset locations
KAGGLE_50 = RAW / "kaggle_50_car_parts"   # download manually from Kaggle, unzip here

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Models
YOLO_BASE = OUTPUTS / "part_detector" / "yolov8n-seg.pt"   # starting weights for our training (downloaded once)
CLIP_MODEL = "ViT-B-32-quickgelu"
CLIP_PRETRAINED = "openai"
TEXT_MODEL = "BAAI/bge-m3"
OCR_MIN_CONF = 0.60                       # OCR lines below this are ignored, not trusted


def catalogue_photo_file(tag):
    """The CLIP vectors of the photos of the real catalogue, one per listing (scripts/29_photo_workflow_test.py)."""
    return OUTPUTS / "photo_index" / tag / "catalogue_photos.npz"


def ensure_dirs():
    for d in (RAW, PROCESSED, CATALOGUE, OUTPUTS):
        d.mkdir(parents=True, exist_ok=True)
