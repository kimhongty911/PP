"""PaddleOCR helpers shared by scripts/04_paddleocr.py and demo.py."""
import os

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def build_ocr(lang="en"):
    """enable_mkldnn=False avoids a crash seen on Windows CPU
    ("ConvertPirAttribute2RuntimeAttribute not support ...")."""
    from paddleocr import PaddleOCR
    base = dict(lang=lang, use_doc_orientation_classify=False,
                use_doc_unwarping=False, use_textline_orientation=False)
    for extra in ({"enable_mkldnn": False}, {}):          # PaddleOCR 3.x
        try:
            return PaddleOCR(**base, **extra)
        except (TypeError, ValueError):
            continue
    return PaddleOCR(lang=lang, use_angle_cls=True)        # older 2.x


def read_text(ocr, path):
    """Return a list of (text, confidence). Works with PaddleOCR 3.x and 2.x."""
    items = []
    if hasattr(ocr, "predict"):                            # 3.x
        for res in ocr.predict(str(path)):
            for t, s in zip(res["rec_texts"], res["rec_scores"]):
                items.append((str(t), float(s)))
    else:                                                  # 2.x
        for page in ocr.ocr(str(path), cls=True) or []:
            for line in page or []:
                _, (t, s) = line
                items.append((str(t), float(s)))
    return items
