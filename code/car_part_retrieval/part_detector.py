"""STEP 1 of a photo search: YOLOv8 looks for the part and crops it.

YOLOv8n-seg is trained on photos of whole cars (scripts/01_train_part_detector.py). Four of its parts are also part
types of the shop: headlights, taillights, side mirrors and wheels (PART_TYPES). find_part() cuts out the most
confident one of them.

When is the crop used? A customer often sends a close-up: the part already fills the photo, and a wrong box would
only cut a piece off. So the look of the crop has to agree with YOLOv8 (crop_is_better()):
  - YOLOv8 is sure of the box (confidence >= FIND_MIN), and
  - CLIP says the same part type for the crop as YOLOv8, and is more sure of it than for the whole photo.
Otherwise the whole photo is searched. Measured in scripts/29_photo_workflow_test.py: on photos of cars in the street
almost 4 times more photos get the right answer (5% -> 20%); close-up photos stay almost the same.

crop_part() is the simple rule before that: always take the most confident box (scripts/18_part_crop_test.py).

The weights: outputs/part_detector/carparts_seg_50ep/weights/best.pt (the Colab run of the team, 50 epochs) or, when
that file is not there, carparts_seg_50ep_rerun (the same recipe on our laptop: 50 epochs, 640 px, batch 16, seed 0).
"""
from .config import OUTPUTS

CONF_MIN = 0.5            # crop_part(): the simple rule
FIND_MIN = 0.7            # find_part(): the rule of the app
CONTEXT = 1.10
WEIGHTS_CANDIDATES = tuple(OUTPUTS / "part_detector" / run / "weights" / "best.pt"
                           for run in ("carparts_seg_50ep", "carparts_seg_50ep_rerun"))
# YOLOv8 class -> part type of the shop
PART_TYPES = {"front_light": "HEADLIGHTS", "front_left_light": "HEADLIGHTS", "front_right_light": "HEADLIGHTS",
              "back_light": "TAILLIGHTS", "back_left_light": "TAILLIGHTS", "back_right_light": "TAILLIGHTS",
              "left_mirror": "SIDE MIRROR", "right_mirror": "SIDE MIRROR", "wheel": "RIM"}


def default_weights():
    """The first trained weights file that exists, else None."""
    return next((p for p in WEIGHTS_CANDIDATES if p.exists()), None)


def load_detector(weights):
    from ultralytics import YOLO
    return YOLO(str(weights))


def square_crop_box(x0, y0, x1, y1, w, h, context=CONTEXT):
    """A square around the part with 10% extra room, inside a photo of w x h pixels."""
    side = min(max(x1 - x0, y1 - y0) * context, w, h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = min(max(cx - side / 2, 0), w - side)
    top = min(max(cy - side / 2, 0), h - side)
    return int(left), int(top), int(left + side), int(top + side)


def crop_part(detector, img, conf_min=CONF_MIN, only=None):
    """img: PIL RGB. only: the YOLOv8 classes to look for (None = all of them).
    Returns (the crop, or the whole photo when no box is sure enough, info dict)."""
    classes = None if only is None else [i for i, name in detector.names.items() if name in only]
    res = detector.predict(img, conf=conf_min, classes=classes, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return img, {"found": False}
    i = int(res.boxes.conf.argmax())
    box = square_crop_box(*(float(v) for v in res.boxes.xyxy[i].tolist()), *img.size)
    return img.crop(box), {"found": True, "class": res.names[int(res.boxes.cls[i])],
                           "conf": float(res.boxes.conf[i]), "box": box}


def find_part(detector, img):
    """(crop, info with "type", "conf" and "box" in pixels), or (None, None) when no part of the shop is found."""
    crop, info = crop_part(detector, img, FIND_MIN, PART_TYPES)
    return (crop, info | {"type": PART_TYPES[info["class"]]}) if info["found"] else (None, None)


def crop_is_better(found_type, crop_best, whole_best):
    """Search with the crop? found_type: what YOLOv8 found. *_best: (part type, similarity) of the nearest photo."""
    return crop_best[0] == found_type and crop_best[1] > whole_best[1]
