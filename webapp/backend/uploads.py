"""Check an uploaded photo before any model sees it."""
import hashlib
import io
import math
import secrets
import warnings
from pathlib import Path

from PIL import Image, ImageOps

FORMATS = ("JPEG", "PNG", "WEBP", "MPO")      # MPO = JPEG with extra pictures, some phones save it
MAX_PIXELS = 60_000_000                       # a 48-megapixel phone photo is fine, a "zip bomb" is not
MIN_SIDE = 32
WORK_SIDE = 2000                              # big enough to read a label, small enough to be fast


class BadPhoto(ValueError):
    """The message is written for the customer."""


def read_photo(data, max_mb=10):
    """bytes -> upright RGB photo of at most WORK_SIDE pixels. Raises BadPhoto."""
    if not data:
        raise BadPhoto("Please choose a photo first.")
    if len(data) > max_mb * 1024 * 1024:
        raise BadPhoto(f"This photo is too big. The limit is {max_mb} MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data), formats=FORMATS)
            width, height = image.size
            if width * height > MAX_PIXELS:
                raise BadPhoto("This photo has too many pixels. Please send a normal phone photo.")
            if min(width, height) < MIN_SIDE:
                raise BadPhoto("This photo is too small to see the part.")
            image = ImageOps.exif_transpose(image).convert("RGB")
    except BadPhoto:
        raise
    except Exception as e:
        raise BadPhoto("We could not open this file. Please send a JPG, PNG or WebP photo.") from e
    image.thumbnail((WORK_SIDE, WORK_SIDE), Image.Resampling.LANCZOS)
    return image


def parse_crop(text, size):
    """"left,top,width,height" as parts of 1 (from the crop box on the page) -> pixels, or None."""
    try:
        x, y, w, h = (float(v) for v in str(text).split(","))
    except ValueError:
        return None
    if not all(map(math.isfinite, (x, y, w, h))):
        return None
    left, top, right, bottom = (min(max(v, 0.0), 1.0) for v in (x, y, x + w, y + h))
    width, height = size
    box = (round(left * width), round(top * height), round(right * width), round(bottom * height))
    big_enough = box[2] - box[0] >= MIN_SIDE and box[3] - box[1] >= MIN_SIDE
    whole_photo = right - left >= 0.98 and bottom - top >= 0.98
    return box if big_enough and not whole_photo else None


def save_photo(image, folder):
    """Save under a random name (never the customer's file name). No camera data is kept."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{secrets.token_hex(12)}.jpg"
    image.save(folder / name, "JPEG", quality=90)
    return name


def photo_sha256(image):
    return hashlib.sha256(image.tobytes()).hexdigest()
