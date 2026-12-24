"""Advice for the user when the system says No Match ("ask for a clearer image").

Idea taken from the senior project's validator (pipeline/preprocessor.py), but used only
to ADVISE, never to block: their validator rejects every photo under 320 px, which
includes every image of our dataset (224 x 224).
Cut-offs were set from our 185 clean test photos and their dark / bright / low-contrast /
blurry versions (scripts/13_bad_photos_test.py conditions), so each tip fires on about 5% or
fewer of the good photos:
  brightness < 60     good photos 5th percentile 65; dark versions median 50
  brightness > 225    good photos 95th percentile 224
  contrast < 30       good photos 5th percentile 42; low-contrast versions median 23
  sharpness < 0.25    sharpness = edge variance / contrast^2 (does not change when a photo is
                      only darker); good photos 5th percentile 0.26; blurry median 0.16
"""
from PIL import ImageFilter, ImageStat

DARK, BRIGHT, LOW_CONTRAST, SHARPNESS_MIN, SMALL = 60, 225, 30, 0.25, 160


def measure(img):
    gray = img.convert("L")
    st = ImageStat.Stat(gray)
    edge_var = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).var[0]
    contrast = st.stddev[0]
    return {"brightness": st.mean[0], "contrast": contrast, "edge_var": edge_var,
            "sharpness": edge_var / max(contrast, 1.0) ** 2, "min_side": min(img.size)}


def photo_tips(img):
    m = measure(img)
    tips = []
    if m["min_side"] < SMALL:
        tips.append("the photo is very small: move closer or use a higher resolution")
    if m["brightness"] < DARK:
        tips.append("the photo is dark: add light")
    elif m["brightness"] > BRIGHT:
        tips.append("the photo is too bright: avoid glare and direct flash")
    if m["contrast"] < LOW_CONTRAST:
        tips.append("low contrast: use a plain background that differs from the part")
    if m["sharpness"] < SHARPNESS_MIN:
        tips.append("the photo looks blurry: hold still and tap to focus")
    return tips
