"""The command-line program with stand-ins for the models: the complete workflow, step by step."""
import sys

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from car_part_retrieval.hybrid_decision import Decision, TextHit

CATALOGUE = """product_id,part_number,category,name,brand,price_usd,stock_quantity,rating,n_ratings,fits
P1,SBA-3300,STARTER,Starter Motor,Bosch,120.00,2,4.1,80,Nissan Altima 2007-2012
P2,H6-AGM-94R,BATTERY,AGM Car Battery,ACDelco,189.50,4,4.6,5100,
P3,8016-103,BATTERY,BlueTop Marine Battery,Optima,299.99,0,4.2,2100,
"""
AXES = {"STARTER": 0, "BATTERY": 1, "RIM": 2}


@pytest.fixture(scope="module")
def cli():
    """Loaded only by the worker that runs these tests: the AI libraries need a lot of memory."""
    pytest.importorskip("faiss")
    pytest.importorskip("open_clip")
    import find_car_part
    return find_car_part


@pytest.fixture
def shop(tmp_path):
    file = tmp_path / "real_shop_catalogue.csv"
    file.write_text(CATALOGUE, encoding="utf-8")
    return file


def photo_vector(kind, score):
    """A photo that is this similar to the gallery photo of one part type."""
    v = np.zeros(4, dtype="float32")
    v[AXES[kind]], v[3] = score, np.sqrt(1 - score ** 2)
    return v


@pytest.fixture
def ask(cli, tmp_path, shop, monkeypatch, capsys):
    """ask(what the whole photo looks like, crop=what the crop looks like, label=...) -> what the program prints."""
    photo = tmp_path / "part.png"
    Image.new("RGB", (300, 300), (120, 120, 120)).save(photo)

    class Branch:
        def __init__(self, tag, use_adapter):
            self.sure, self.low, self.name = 0.8, 0.65, "stand-in"
            self.labels, self.index = np.array(list(AXES)), range(3)

        def look(self, image):
            kind, score = run.whole if image.size == (300, 300) else run.crop
            near = [(kind, score, "a")] + [(k, 0.0, "b") for k in AXES if k != kind]
            return photo_vector(kind, score), near

    def find_part(detector, image):
        if run.crop is None:
            return None, None
        return image.crop((0, 0, 99, 99)), {"type": run.yolo, "conf": 0.9, "box": (0, 0, 99, 99)}

    def run(kind, score, *options, crop=None, yolo=None, label=None):
        run.whole, run.crop, run.yolo = (kind, score), crop, yolo
        monkeypatch.setattr(cli, "ImageBranch", Branch)
        monkeypatch.setattr(cli, "read_label", lambda photo, cat: label or cli.Label())
        monkeypatch.setattr("car_part_retrieval.part_detector.load_detector", lambda weights: None)
        monkeypatch.setattr("car_part_retrieval.part_detector.default_weights", lambda: photo)      # any file
        monkeypatch.setattr("car_part_retrieval.part_detector.find_part", find_part)
        monkeypatch.setattr(sys, "argv", ["find_car_part.py", str(photo), "--no-image", "--catalogue", str(shop), *options])
        cli.main()
        return capsys.readouterr().out
    return run


pytestmark = pytest.mark.xdist_group("ai_libraries")          # one worker for the whole file (--dist loadgroup)


@pytest.mark.req("FR-01")
def test_sure_answer(ask):
    out = ask("STARTER", 0.9)
    assert "4. Answer: [ MATCH ] STARTER" in out and 'route "image"' in out and "Looks like STARTER" in out
    assert "SBA-3300" in out and "fits: Nissan Altima 2007-2012" in out
    assert "no light, mirror or wheel found -> searching with the whole photo" in out


@pytest.mark.req("FR-01", "FR-07")
def test_unsure_answer_says_probably_and_still_shows_the_parts(ask):
    out = ask("STARTER", 0.7)
    assert 'route "image, not sure"' in out and "Probably STARTER" in out and "SBA-3300" in out


@pytest.mark.req("FR-07")
def test_no_match_shows_no_parts(ask):
    out = ask("STARTER", 0.6)
    assert "[ NO MATCH ]" in out and "SBA-3300" not in out
    assert "[ NO MATCH ]" in ask("STARTER", 0.7, "--threshold", "0.8")       # one own limit: no "probably"


@pytest.mark.req("FR-02")
def test_the_crop_is_searched_when_its_look_agrees_with_yolo(ask):
    out = ask("STARTER", 0.4, crop=("RIM", 0.85), yolo="RIM")
    assert "Probably RIM" in out and "found RIM (90% sure) -> searching with the crop" in out and "[ MATCH ] RIM" in out
    out = ask("STARTER", 0.4, crop=("BATTERY", 0.75), yolo="RIM")
    assert "the whole photo is the better view" in out and "[ NO MATCH ]" in out
    assert "not used (--no-yolo)" in ask("STARTER", 0.4, "--no-yolo", crop=("RIM", 0.75), yolo="RIM")


@pytest.mark.req("FR-03")
def test_the_text_branch(ask, cli):
    number = cli.Label(["Optima", "8016-103"], [TextHit("8016-103", "exact", 100.0, "8016-103")])
    assert "[ MATCH ] 8016-103" in ask("STARTER", 0.6, label=number)
    words = cli.Label(["BlueTop Marine Battery"], [], ("BATTERY", 0.9), np.array([0.1, 0.5, 0.9]))
    out = ask("BATTERY", 0.6, label=words)
    assert 'route "label words + image"' in out and "Words mean    : BATTERY (similarity 0.900)" in out
    assert out.index("8016-103") < out.index("H6-AGM-94R")                   # the words decide which part comes first
    assert "[ NO MATCH ]" in ask("STARTER", 0.6, label=words)                # look and words do not agree


def test_the_order_of_the_parts(cli, shop, tmp_path, monkeypatch):
    cat = pd.read_csv(shop, dtype=str).fillna("")
    numbers = lambda *a, **kw: cli.parts_in_order(cat, *a, **kw)["part_number"].tolist()      # noqa: E731
    battery = Decision("MATCH", "BATTERY", "image", "")
    monkeypatch.setattr(cli, "catalogue_photo_file", lambda tag: tmp_path / "photos.npz")
    assert numbers(battery) == ["H6-AGM-94R", "8016-103"]                    # nothing is known: the most ratings first
    np.savez(tmp_path / "photos.npz", product_id=np.array(["P2", "P3"]), vectors=np.eye(2, dtype="float32"))
    assert numbers(battery, look=np.array([0.2, 0.8], dtype="float32")) == ["8016-103", "H6-AGM-94R"]
    assert numbers(Decision("MATCH", "8016-103", "exact part number", "")) == ["8016-103"]
    assert numbers(Decision("NO MATCH", None, "none", "")) == []


def test_one_line_per_part(cli, shop):
    cat = pd.read_csv(shop, dtype=str).fillna("")
    assert cli.row_lines(cat.iloc[2:]) == ["  8016-103       BlueTop Marine Battery | Optima | $299.99 | out of stock | 4.2 stars (2100 ratings)"]


def test_each_catalogue_and_each_model_has_its_own_limit(shop, tmp_path):
    from car_part_retrieval.no_match import low_threshold_for, text_threshold_for
    assert text_threshold_for(shop)[1] == "text_threshold_real"
    assert text_threshold_for(tmp_path / "shop_catalogue.csv")[1] == "text_threshold"
    assert low_threshold_for("vitl14") < low_threshold_for("original")
    assert low_threshold_for("no such model") is None
