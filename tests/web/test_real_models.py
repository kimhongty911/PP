"""The real models with the real catalogue: CLIP ViT-L/14 + adapter, PP-OCRv6 and BGE-M3, without internet.

    python -m pytest -m models        about 2 minutes; needs the model files and about 4 GB of free memory

The other tests use stand-in models. These few show that the real ones are connected in the right way. How often the
models are right is measured in docs/RESULTS.md, not here.
"""
import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.manage import setup
from backend.settings import Settings

pytestmark = pytest.mark.models
req = pytest.mark.req
DEMO = Path(__file__).parents[2] / "demo" / "photos"


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    """The whole web app. Every connection to another computer fails, also while the models are loaded."""
    connect = socket.socket.connect

    def only_this_computer(sock, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1"):
            raise OSError(f"no internet in this test: {address}")
        return connect(sock, address)
    settings = Settings(env="uat", var_dir=tmp_path_factory.mktemp("var"), backup_hours=0, photo_searches_per_minute=500,
                        text_searches_per_minute=500)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", only_this_computer)
        try:
            setup(settings)
            app = create_app(settings)
            app.state.engines.warm_up()
        except (FileNotFoundError, StopIteration) as e:
            pytest.skip(f"model files are missing: {e}")
        with TestClient(app, base_url="http://127.0.0.1") as client:
            yield client


def photo(shop, name):
    file = DEMO / name
    if not file.exists():
        pytest.skip(f"{file} is not on this computer (photos are not in git)")
    r = shop.post("/api/v1/search/photo", files={"photo": (name, file.read_bytes(), "image/jpeg")})
    assert r.status_code == 200, r.text
    return r.json()


def text(shop, words):
    r = shop.get("/api/v1/search/text", params={"q": words})
    assert r.status_code == 200, r.text
    return r.json()


@req("FR-03", "NFR-10")
def test_the_number_on_the_box_decides(shop):
    answer = photo(shop, "2_oil_filter_label.jpg")
    assert answer["status"] == "MATCH" and answer["route"] == "exact part number"
    assert answer["parts"][0]["part_number"] == "PH4967"


@req("FR-01", "NFR-10")
def test_a_part_without_a_label_is_known_by_its_look(shop):
    answer = photo(shop, "1_battery.jpg")
    assert answer["status"] == "MATCH" and answer["route"] == "image" and answer["part_type"] == "BATTERY"


@req("FR-02", "NFR-10")
def test_yolo_finds_the_headlight_of_a_whole_car(shop):
    answer = photo(shop, "3_whole_car.jpg")
    assert answer["found_part"]["part_type"] == "HEADLIGHTS" and answer["found_part"]["used"] is True
    assert (answer["status"], answer["route"], answer["part_type"]) == ("MATCH", "image, not sure", "HEADLIGHTS")


@req("FR-06", "NFR-10")
@pytest.mark.parametrize("words, code", [("car battery", "BATTERY"), ("démarreur", "STARTER"), ("spark plug toyota", "SPARK PLUG")])
def test_words_find_the_part_type(shop, words, code):
    answer = text(shop, words)
    assert answer["status"] == "MATCH" and answer["part_type"] == code


@req("FR-07", "NFR-10")
@pytest.mark.parametrize("words", ["banana", "winter jacket for children"])
def test_things_that_are_no_car_parts_get_no_match(shop, words):
    assert text(shop, words)["status"] == "NO MATCH"
