"""The senior project's decision rules, copied from their code so we can test them on OUR data.

Source: Senior Work/image-search-main (Eng Sothy). Copied as faithfully as possible:
  validate      pipeline/preprocessor.py        validate_image_full(): images < 320 px are rejected (HTTP 422)
  preprocessing pipeline/adaptive_preprocessor.py AdaptivePreprocessor.preprocess() (query only;
                                                  their gallery images are embedded raw)
  crop          app/api/endpoints.py            70% centre crop when YOLO finds nothing
  score         search/faiss_index.py           HNSW L2 index -> similarity = 1 / (1 + squared L2)
                app/api/endpoints.py            final score = alpha * image similarity, alpha = 0.75
                                                when OCR confidence < 0.5 (0.4 when text is read)
  "no match"    app/api/endpoints.py            NO_MATCH_THRESHOLD = 0.35 (fixed, never tuned). Below it
                                                they show a warning but STILL return the results.
  part number   app/api/endpoints.py            extract_part_number() regex
"""
import re

from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageStat

MIN_DIMENSION = 320
NO_MATCH_THRESHOLD = 0.35
LOW_CONFIDENCE = 0.6
ALPHA_NO_TEXT = 0.75
ALPHA_WITH_TEXT = 0.4


def rejected_by_validator(img):
    w, h = img.size
    return w < MIN_DIMENSION or h < MIN_DIMENSION


# ---------------------------------------------------------------- adaptive preprocessing
def _analyze(image):
    gray = image.convert("L")
    stat = ImageStat.Stat(gray)
    brightness, contrast = stat.mean[0], stat.stddev[0]
    blurred = gray.filter(ImageFilter.GaussianBlur(radius=2))
    noise = abs(stat.stddev[0] - ImageStat.Stat(blurred).stddev[0])
    return {"is_dark": brightness < 60, "is_bright": brightness > 200,
            "is_low_contrast": contrast < 30, "is_high_contrast": contrast > 80,
            "is_noisy": noise > 10}


def _params(a):
    p = {"denoise_enabled": True, "denoise_strength": "medium", "contrast_enhance": 1.2,
         "brightness_adjust": 0, "sharpen": False}
    if a["is_dark"]:
        p.update(contrast_enhance=1.5, brightness_adjust=30, denoise_enabled=False, sharpen=True)
    elif a["is_bright"]:
        p.update(contrast_enhance=1.0, brightness_adjust=-20, denoise_strength="light")
    elif a["is_low_contrast"]:
        p.update(contrast_enhance=1.4, denoise_strength="medium")
    elif a["is_high_contrast"]:
        p.update(contrast_enhance=1.0, denoise_strength="light")
    if a["is_noisy"] and p["denoise_enabled"]:
        p["denoise_strength"] = "strong"
    return p


def adaptive_preprocess(image, size=(640, 640)):
    image = ImageOps.exif_transpose(image).convert("RGB")
    p = _params(_analyze(image))
    if p["denoise_enabled"]:
        s = p["denoise_strength"]
        if s == "light":
            image = image.filter(ImageFilter.MedianFilter(size=3))
        elif s == "medium":
            image = image.filter(ImageFilter.GaussianBlur(radius=1)).filter(ImageFilter.MedianFilter(size=3))
        elif s == "strong":
            image = image.filter(ImageFilter.GaussianBlur(radius=2))
    if p["brightness_adjust"]:
        image = ImageEnhance.Brightness(image).enhance(1.0 + p["brightness_adjust"] / 100)
    image = ImageEnhance.Contrast(image).enhance(p["contrast_enhance"])
    if p["sharpen"]:
        image = image.filter(ImageFilter.SHARPEN)
    return ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)


def center_crop_70(image):
    w, h = image.size
    return image.crop(((w - w * 0.7) / 2, (h - h * 0.7) / 2, (w + w * 0.7) / 2, (h + h * 0.7) / 2))


def query_no_detection(image):
    """Their query path when YOLO misses: adaptive preprocessing + 70% centre crop."""
    return center_crop_70(adaptive_preprocess(image))


def query_full(image):
    """Their query path when YOLO boxes the whole part (tight product photo): preprocessing only."""
    return adaptive_preprocess(image)


# ---------------------------------------------------------------- score + "no match"
def senior_score(cosine, alpha=ALPHA_NO_TEXT):
    """cosine of unit vectors -> their final score. Squared L2 = 2 - 2*cosine."""
    return alpha / (1.0 + (2.0 - 2.0 * cosine))


# ---------------------------------------------------------------- part number regex
_PATTERNS = [r"\b[A-Z]{2,4}\d{2,5}[A-Z]?\b", r"\b[A-Z]{1,4}\d{2,4}[/-]\d{1,4}\b", r"\b\d{4,6}[A-Z]{1,4}\b"]


def senior_extract_part_number(text):
    if not text:
        return None
    for pattern in _PATTERNS:
        matches = re.findall(pattern, text.upper())
        if matches:
            return max(matches, key=len)
    return None
