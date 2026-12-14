"""Optional YOLOv8 step: find the part in the photo and crop it before CLIP (first deck workflow:
"YOLOv8 detects and crops the car part").

Rule: the most confident box (confidence >= CONF_MIN) is cut out as a square with 10% extra
context (the same crop rule as scripts/14_real_photos.py). No confident box -> the WHOLE photo is
used. We do not copy the senior project's fallback (a 70% centre crop): on our clean test it
dropped Recall@1 from 0.708 to 0.405 (scripts/12_compare.py, "R@1_if_yolo_misses").

Weights: put Member 4's Colab best.pt at outputs/yolo/carparts_seg/weights/best.pt (default of
demo.py --detect) or pass --weights. The YOLO classes are body parts (lights, mirrors, wheels,
bumpers ...); for the crop only the box matters, the YOLO class name is just shown to the user.
"""
CONF_MIN = 0.5
CONTEXT = 1.10


def load_detector(weights):
    from ultralytics import YOLO
    return YOLO(str(weights))


def square_crop_box(x0, y0, x1, y1, w, h, context=CONTEXT):
    side = min(max(x1 - x0, y1 - y0) * context, w, h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = min(max(cx - side / 2, 0), w - side)
    top = min(max(cy - side / 2, 0), h - side)
    return int(left), int(top), int(left + side), int(top + side)


def crop_part(detector, img, conf_min=CONF_MIN):
    """img: PIL RGB. Returns (image to search with, info dict)."""
    res = detector.predict(img, conf=conf_min, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return img, {"found": False}
    i = int(res.boxes.conf.argmax())
    x0, y0, x1, y1 = (float(v) for v in res.boxes.xyxy[i].tolist())
    box = square_crop_box(x0, y0, x1, y1, *img.size)
    return img.crop(box), {"found": True, "class": res.names[int(res.boxes.cls[i])],
                           "conf": float(res.boxes.conf[i]), "box": box}
