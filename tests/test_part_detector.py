"""Step 1 of a photo search, the YOLOv8 crop (car_part_retrieval/part_detector.py), without a model."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from car_part_retrieval.part_detector import (
    PART_TYPES,
    WEIGHTS_CANDIDATES,
    crop_is_better,
    crop_part,
    find_part,
    square_crop_box,
)


class Boxes(SimpleNamespace):
    def __len__(self):
        return len(self.conf)


class Detector:
    """Answers like YOLOv8: boxes = [(class name, confidence, (x0, y0, x1, y1))]."""
    names = {0: "back_bumper", 1: "front_light", 2: "wheel"}

    def __init__(self, *boxes):
        self.boxes = boxes

    def predict(self, img, conf, classes, verbose):
        number = {name: i for i, name in self.names.items()}
        keep = [b for b in self.boxes if b[1] >= conf and (classes is None or number[b[0]] in classes)]
        boxes = Boxes(conf=np.array([b[1] for b in keep]), cls=np.array([number[b[0]] for b in keep]),
                      xyxy=np.array([b[2] for b in keep], dtype=float))
        return [SimpleNamespace(boxes=boxes, names=self.names)]


PHOTO = Image.new("RGB", (800, 600))
BUMPER, LIGHT = ("back_bumper", 0.95, (0, 300, 800, 600)), ("front_light", 0.80, (100, 100, 300, 200))


def test_the_weights_of_the_team_run_come_first():
    assert WEIGHTS_CANDIDATES[0].parts[-3:] == ("carparts_seg_50ep", "weights", "best.pt")


def test_the_crop_is_a_square_inside_the_photo():
    left, top, right, bottom = square_crop_box(700, 10, 790, 60, 800, 600)
    assert right - left == bottom - top and 0 <= left and right <= 800 and top >= 0 and bottom <= 600
    assert left <= 700 and right >= 790


def test_only_a_part_that_the_shop_sells_is_cut_out():
    assert crop_part(Detector(BUMPER, LIGHT), PHOTO)[1]["class"] == "back_bumper"      # the simple rule of step 18
    crop, found = find_part(Detector(BUMPER, LIGHT), PHOTO)
    assert (found["type"], found["conf"]) == ("HEADLIGHTS", 0.80) and crop.size[0] in (220, 221)


@pytest.mark.parametrize("boxes", [(), (BUMPER,), (("wheel", 0.6, (0, 0, 90, 90)),)])
def test_no_crop_without_a_sure_box(boxes):
    assert find_part(Detector(*boxes), PHOTO) == (None, None)


@pytest.mark.parametrize("crop, whole, better", [
    (("RIM", 0.70), ("BRAKE ROTOR", 0.60), True),
    (("RIM", 0.70), ("RIM", 0.75), False),                     # a close-up: the whole photo is the better view
    (("BRAKE ROTOR", 0.70), ("RIM", 0.60), False)])            # CLIP does not see what YOLOv8 sees
def test_the_look_of_the_crop_has_to_agree(crop, whole, better):
    assert crop_is_better("RIM", crop, whole) is better


def test_the_part_types_are_types_of_the_shop():
    import pandas as pd

    from car_part_retrieval.config import CATALOGUE
    assert set(PART_TYPES.values()) <= set(pd.read_csv(CATALOGUE / "part_type_names.csv")["category"])
