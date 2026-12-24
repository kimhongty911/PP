"""The JSON API for other programs."""
import pytest

from .conftest import png

req = pytest.mark.req


@req("FR-20", "FR-01", "FR-08")
def test_photo_search(client):
    r = client.post("/api/v1/search/photo", files={"photo": ("a.png", png("OIL FILTER", 0.9, ["PH4967"]), "image/png")})
    data = r.json()
    assert r.status_code == 200 and data["status"] == "MATCH" and data["route"] == "exact part number"
    assert data["parts"][0]["part_number"] == "PH4967" and data["parts"][0]["price_usd"] == 4.14
    assert data["candidates"][0] == {"part_type": "OIL FILTER", "similarity": pytest.approx(0.9, abs=1e-5)}
    assert data["label_text"] == ["PH4967"] and data["limit"] == 0.65 and data["found_part"] is None
    assert data["label_meaning"]["part_type"] == "OIL FILTER"
    assert client.get(f"/api/v1/search/{data['search_id']}").json() == data   # the same answer again


@req("FR-20", "FR-07")
def test_no_match_has_no_parts_but_tips(client):
    data = client.post("/api/v1/search/photo", files={"photo": ("a.png", png("STARTER", 0.4, colour=(9, 9, 9)), "image/png")}).json()
    assert data["status"] == "NO MATCH" and data["parts"] == [] and data["part_type"] is None
    assert any("dark" in t for t in data["tips"])


@req("FR-20", "FR-07")
def test_an_unsure_answer_can_be_seen_in_the_route(client):
    data = client.post("/api/v1/search/photo", files={"photo": ("a.png", png("STARTER", 0.7), "image/png")}).json()
    assert (data["status"], data["route"], data["part_type"]) == ("MATCH", "image, not sure", "STARTER")
    assert data["message"].startswith("Probably STARTER") and data["parts"]


@req("FR-20", "FR-04", "FR-06")
def test_text_search(client):
    assert client.get("/api/v1/search/text", params={"q": "PH4967"}).json()["parts"][0]["part_number"] == "PH4967"
    data = client.get("/api/v1/search/text", params={"q": "car battery"}).json()
    assert data["part_type"] == "BATTERY" and [p["part_number"] for p in data["parts"]] == ["H6-AGM-94R", "8016-103"]
    hints = client.get("/api/v1/search/text", params={"q": "PH4968"}).json()
    assert hints["status"] == "NO MATCH" and hints["similar_numbers"][0]["part_number"] == "PH4967"


@req("FR-20", "FR-10")
def test_catalogue(client):
    data = client.get("/api/v1/parts", params={"part_type": "BRAKE PAD", "size": 2}).json()
    assert data["total"] == 3 and len(data["parts"]) == 2
    assert client.get("/api/v1/parts/0 986 424 720").json()["brand"] == "Bosch"
    assert client.get("/api/v1/parts/90915-yzzd2").json()["part_number"] == "90915-YZZD2"


@req("FR-20", "NFR-08")
def test_errors_are_json(client):
    for r, status in ((client.get("/api/v1/parts/NOPE-000"), 404), (client.get("/api/v1/search/nope"), 404),
                      (client.get("/api/v1/search/text"), 400), (client.get("/api/v1/parts?size=5000"), 400),
                      (client.get("/api/v1/nothing"), 404), (client.delete("/api/v1/parts"), 405),
                      (client.post("/api/v1/search/photo", files={"photo": ("a.png", b"x", "image/png")}), 400)):
        assert r.status_code == status and set(r.json()) == {"error", "detail"}, r.text


@req("FR-20")
def test_description_of_the_api(client):
    paths = client.get("/api/openapi.json").json()["paths"]
    assert "/api/v1/search/photo" in paths and not any(p.startswith(("/staff", "/admin")) for p in paths)
