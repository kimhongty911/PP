"""Unit tests for the real-data code: the part-type word rules (car_part_retrieval/part_types.py),
the fast part-number search used by the real tests (find_part_numbers) and the real catalogue
file written by scripts/19_get_real_data.py (checked only when it exists).

Run either way:
    pytest                       # from the project root (car-part-retrieval)
    python tests/test_real_data.py   # no pytest needed; prints PASS/FAIL
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import numpy as np

from car_part_retrieval.config import CATALOGUE
from car_part_retrieval.hybrid_decision import find_part_numbers, fold, match_part_numbers
from car_part_retrieval.part_types import RULES, blocked_for, mentioned_types, part_type_of


def test_real_titles_get_their_type():
    cases = {
        "NGK (3951) TR55 V-Power Spark Plug, Pack of 1": "SPARK PLUG",
        "Headlight Assembly for 2007-2013 Chevy Silverado Black Housing (Bulbs not included)": "HEADLIGHTS",
        "Stant 45359 Thermostat - 195 Degrees Fahrenheit": "THERMOSTAT",
        "ACDelco 48AGM Professional AGM Automotive BCI Group 48 Battery": "BATTERY",
        "Remy 16133 Premium Remanufactured Starter": "STARTER",
        "03 jetta alternator": "ALTERNATOR",
        "03 durango front calipers without pads": "BRAKE CALIPER",
        "07 dodge charger water pump": "WATER PUMP",
    }
    for text, want in cases.items():
        assert part_type_of(text) == want, (text, part_type_of(text))


def test_accessories_tools_and_home_items_get_no_type():
    for text in ("oil filter wrench", "car battery charger", "nest thermostat", "digital calipers",
                 "spark plug socket", "brake pads and rotor kit", "Battery for Dyson V6 cordless vacuum 21.6V",
                 "Oakley Turbine Rotor replacement lenses", "Gear Shift Knob Cover leather", "power mirror switch",
                 "ge refrigerator fan motor", "starter sourdough", "02 explorer thermostat housing without thermostat"):
        assert part_type_of(text) is None, (text, part_type_of(text))


def test_eye_check_mistakes_stay_out():
    # real Amazon titles that the first rules got wrong (found by the eye check, docs/REAL_DATA.md)
    for text in ("Honda 14320-Z8D-000 Camshaft Pulley", "Moroso 62080 Cylinder Head Stand",
                 "2005 -2011 Chrysler 300 Engine Block Heaters", "Hopkins Towing Solutions FloTool 10111/6 Mixmizer Injector",
                 "Club Car DS Heavy Duty Deluxe Rear Leaf Spring Kit by MODZ", "Moog K6723 Idler Arm Bracket",
                 "Metra 95-6534B Double Din Radio Dash Install Kit for Chrysler 07-08",
                 "Metra DP-3003 Double Din Dash Panel for 1995-2002 GM SUV/Trucks",       # "din dash" is not "in-dash"
                 "Genuine GM Delphi 5 Pin Fuse Box Relay # 15328867 / 8867 - Set of 4",
                 "Dorman 923-030 Tail Light Circuit Board Compatible with Select Dodge Models",
                 "NewYall Radiator Coolant Reservoir Overflow Tank Cap w/Joint",
                 "New Starter Compatible with John Deere LA145 LA165 LA175 22HP-26HP Engine 2006-2009",
                 "Dorman 56398 Engine Water Pump Inlet Tube for Select Dodge / Jeep Models",
                 "Wiseco WPC148 Crankshaft Assembly for Yamaha Rhino/Grizzly 660cc", "Stant 27286 Thermostat Seal, Medium",
                 "Metra 99-7358 Hyundai/Kia Multi 2005-2010 Single DIN/Double DIN (Black)",   # a dash kit, not a radio
                 "12V 12Ah Battery for Rollplay 12 Volt GMC Chevy Pickup Child Ride On Car",
                 "DB Electrical 410-12486 Starter for Clark and Daewoo Lift Trucks, Crusader Engines, Mercruiser Engines",
                 "COMET INDUSTRIES Torque Converter Kit - 10 Tooth, 3/4in. Bore"):
        assert part_type_of(text) is None, (text, part_type_of(text))
    # ... while the real part, sold WITH such a piece, keeps its type
    keep = {"Taillights with Circuit Board Driver and Passenger Replacements for 02-06 Dodge Ram Pickup Truck": "TAILLIGHTS",
            "KARPAL Engine Coolant Recovery Expansion Tank and Cap Compatible With Ford 2013-2018 C-Max": "OVERFLOW TANK",
            "3 Piece Front Steering Kit Idler Arm, Pitman Arm 4 Grooves and Idler Arm Bracket Assembly": "IDLER ARM",
            "MotoRad 416-180 Thermostat with Seal": "THERMOSTAT",
            "Single Din In-Dash Car Stereo Receiver with Bluetooth and USB": "RADIO",
            "DB Electrical 400-24025 Alternator for 1.8L 2.0L Volkswagen Beetle Golf 1999-2005": "ALTERNATOR"}
    for text, want in keep.items():
        assert part_type_of(text) == want, (text, part_type_of(text))


def test_spanish_rules_and_mentions():
    assert part_type_of("bujias ngk", "es") == "SPARK PLUG"
    assert part_type_of("pastillas de freno", "es") == "BRAKE PAD"
    assert part_type_of("adaptador radio coche 2 din", "es") is None
    assert mentioned_types("oil filter wrench") == ["OIL FILTER"]
    assert blocked_for("camo gear shift cover", "SHIFT KNOB")
    assert not blocked_for("shift knob naked", "SHIFT KNOB")


def test_rules_cover_the_50_types():
    assert len(RULES) == 50


def test_find_part_numbers_same_answer_as_matching_only_visible_rows():
    rng = np.random.default_rng(0)
    numbers = ["BKR5EIX-11", "BKR6EIX-11", "0986424720", "W712/80", "W712/75", "90915-YZZD2", "PH3600", "51515"]
    queries = ["bkr5eix11", "BKR6E1X-11", "0 986 424 72O", "w 712/8", "90915-YZD2", "ph3600 filter", "nothing"]
    for q in queries:
        exact, close = find_part_numbers([q], numbers, always_close=True)
        for _ in range(20):
            vis = rng.random(len(numbers)) < 0.6
            seen = [n for n, v in zip(numbers, vis) if v]
            want = [h.part_number for h in match_part_numbers([q], seen)]
            ex = [h.part_number for h in exact if h.part_number in seen]
            got = ex or [h.part_number for h in close if h.part_number in seen]
            assert got == want, (q, seen, got, want)


def _step19():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "code" / "scripts" / "19_get_real_data.py"
    spec = importlib.util.spec_from_file_location("get_real_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_step19_listing_rules():
    s19 = _step19()
    # part number: Manufacturer Part Number first; junk, too short, no digit or an Amazon id -> next key / none
    assert s19.clean_pn({"Manufacturer Part Number": "BKR6EIX-11", "Item model number": "X1"}) == "BKR6EIX-11"
    assert s19.clean_pn({"Manufacturer Part Number": "N/A", "Item model number": "41-993"}) == "41-993"
    assert s19.clean_pn({"Manufacturer Part Number": "B07XYZ1234"}) == ""          # an ASIN, not a part number
    assert s19.clean_pn({"Manufacturer Part Number": "1234"}) == ""                # too short
    assert s19.clean_pn({"Manufacturer Part Number": "UNIVERSAL"}) == ""
    assert s19.clean_pn({"Manufacturer Part Number": "12V Rotation:"}) == ""       # a spec line
    assert s19.clean_pn({"Manufacturer Part Number": "1234-Parent", "Part Number": "PSBR2024/0/0/0"}) == "PSBR2024/0/0/0"
    assert s19.clean_pn({"Model": "Spoiler1"}) == ""                               # a word, not a number
    assert s19.clean_pn({"Manufacturer Part Number": "85-95 22R 22RE"}) == ""      # a fit list (years first)
    # category path must agree with the type; a generic leaf only counts when the path ends there
    assert s19.path_ok("BRAKE PAD", "Replacement Parts > Brake System > Brake Pads")
    assert not s19.path_ok("BRAKE PAD", "Tools & Equipment > Brake Tools")
    assert s19.path_ok("SPOILER", "Replacement Parts > Body & Trim > Body")
    assert not s19.path_ok("SPOILER", "Replacement Parts > Body & Trim > Body > Door Handles")
    assert s19.path_ok("OIL PAN", "Replacement Parts > Engines & Engine Parts > Engine Parts")
    assert s19.path_ok("OIL PAN", "Replacement Parts > Engines & Engine Parts > Engine Parts > Oil Pans")
    assert not s19.path_ok("OIL PAN", "Replacement Parts > Engines & Engine Parts > Engine Parts > Dipsticks & Tubes")
    assert s19.first_available({"Date First Available": "December 2, 2021"}) == "2021-12-02"
    assert s19.first_available({}) == ""


def test_real_catalogue_file_if_present():
    f = CATALOGUE / "real_shop_catalogue.csv"
    if not f.exists():
        return
    import pandas as pd
    cat = pd.read_csv(f, dtype=str).fillna("")
    assert cat["product_id"].is_unique
    keys = cat["part_number"].map(fold)
    assert keys.is_unique and (keys.str.len() >= 5).all()
    assert cat.groupby("category").size().max() <= 40
    assert (cat["data_source"].str.contains("Amazon")).all()
    assert set(cat["category"]) <= set(RULES)


# ---- standalone runner (so the file works without pytest) ----------------------------
if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            passed += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  {t.__name__}: {e!r}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
