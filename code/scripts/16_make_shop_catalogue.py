"""STEP 16 - Build the SYNTHETIC shop catalogue (no real shop catalogue exists).

Writes data/catalogue/shop_catalogue.csv: 200 rows. find_car_part.py uses it when the real catalogue is not there.

Why it fits this project (not a generic product list):
  - category = exactly our 50 image classes, so the photo route and the label route agree.
  - part_number = the 200 MADE-UP numbers of data/catalogue/made_up_part_numbers.csv (step 15), in 4
    real-world number styles. So the simulated label photos of step 15 are found in this catalogue.
  - Each brand uses one number style, as real brands do. Brands are INVENTED names.
  - Prices sit inside a hand-set range per part type; the brand's tier (economy / standard /
    premium) decides low, middle or high in that range.
  - Cheap parts (filters, plugs) have more stock than expensive ones (engines, gearboxes).
  - Same seed -> same file. The script checks every rule before it writes anything.

Everything here is made up. Vehicle names in "fits" are real models, but the fitments are random.
Run: python scripts/16_make_shop_catalogue.py
"""
import re
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from car_part_retrieval.config import CATALOGUE
from car_part_retrieval.hybrid_decision import fold

SEED = 0
SOURCE = CATALOGUE / "made_up_part_numbers.csv"
OUT = CATALOGUE / "shop_catalogue.csv"
FIRST_DAY, LAST_DAY = date(2024, 1, 1), date(2026, 12, 14)
COLUMNS = ["product_id", "part_number", "category", "name", "brand", "fits", "price_usd",
           "stock_quantity", "rating", "description", "created_at", "data_source"]

# number style of each made-up part number (step 15) -> the 3 brands that use it: (name, tier)
STYLES = [
    (r"\d{5}-[A-Z0-9]{5}", [("Kazuro", "standard"), ("Minaki", "premium"), ("Tessara", "economy")]),    # 90915-YZZD2
    (r"0986\d{6}", [("Brennwerk", "premium"), ("Valdora", "standard"), ("Hartlin", "economy")]),       # 0 986 xxx xxx
    (r"[A-Z]{3}\d[A-Z]{3}", [("Ignara", "premium"), ("Sparvik", "standard"), ("Corvane", "economy")]),  # BKR6EIX
    (r"\d{5}-[A-Z]{3}-[A-Z]\d{2}", [("Nakaro", "standard"), ("Ozuma", "premium"), ("Keitora", "economy")]),  # 15400-PLM-A02
]
TIER_SPOT = {"economy": (0.0, 0.4), "standard": (0.3, 0.7), "premium": (0.6, 1.0)}  # place in price range
TIER_WORD = {"economy": "Budget", "standard": "OEM-quality", "premium": "Premium"}
WARRANTY = {"economy": 6, "standard": 12, "premium": 24}  # months
RATING_MEAN = {"economy": 3.7, "standard": 4.1, "premium": 4.4}

VEHICLES = [("Toyota", "Camry", 2012, 2024), ("Toyota", "Corolla", 2014, 2024), ("Toyota", "Prius", 2010, 2022),
            ("Toyota", "Highlander", 2014, 2023), ("Toyota", "Hilux", 2015, 2024), ("Lexus", "RX 350", 2010, 2022),
            ("Lexus", "LX 570", 2008, 2021), ("Honda", "Civic", 2012, 2024), ("Honda", "CR-V", 2012, 2023),
            ("Hyundai", "Tucson", 2015, 2024), ("Kia", "Sorento", 2015, 2023), ("Ford", "Ranger", 2012, 2024),
            ("Mitsubishi", "Pajero Sport", 2016, 2024), ("Nissan", "Navara", 2015, 2024),
            ("Mazda", "CX-5", 2013, 2024), ("Isuzu", "D-Max", 2012, 2024)]

# part type: (price range in USD, noun for the description, what it does, 4 product names = type 1..4)
PARTS = {
    "AIR COMPRESSOR": ((150, 450), "A/C compressor", "pumps refrigerant for the air conditioning",
                       ["A/C Compressor, 7-Groove Pulley", "A/C Compressor, 6-Groove Pulley",
                        "A/C Compressor with Clutch", "Remanufactured A/C Compressor"]),
    "ALTERNATOR": ((90, 350), "alternator", "charges the battery while the engine runs",
                   ["Alternator 90A", "Alternator 120A", "Alternator 150A, High Output", "Remanufactured Alternator 100A"]),
    "BATTERY": ((60, 220), "car battery", "starts the engine and powers the electrics",
                ["Car Battery 45Ah", "Car Battery 60Ah", "Car Battery 75Ah, Maintenance-Free", "AGM Start-Stop Battery 70Ah"]),
    "BRAKE CALIPER": ((40, 180), "brake caliper", "presses the pads onto the brake rotor",
                      ["Front Brake Caliper, Left", "Front Brake Caliper, Right",
                       "Rear Brake Caliper, Left", "Rear Brake Caliper, Right"]),
    "BRAKE PAD": ((15, 80), "brake pad set", "gives quiet, steady stopping power",
                  ["Front Brake Pad Set, Ceramic", "Front Brake Pad Set, Semi-Metallic",
                   "Rear Brake Pad Set, Ceramic", "Rear Brake Pad Set, Organic"]),
    "BRAKE ROTOR": ((25, 120), "brake rotor", "turns braking into heat without warping",
                    ["Front Brake Rotor, Vented", "Front Brake Rotor, Drilled and Slotted",
                     "Rear Brake Rotor, Solid", "Rear Brake Rotor, Vented"]),
    "CAMSHAFT": ((80, 400), "camshaft", "opens and closes the engine valves on time",
                 ["Intake Camshaft", "Exhaust Camshaft", "Performance Camshaft, Stage 1", "Remanufactured Camshaft"]),
    "CARBERATOR": ((40, 250), "carburetor", "mixes air and fuel for older engines",
                   ["Carburetor, 1-Barrel", "Carburetor, 2-Barrel", "Carburetor, 4-Barrel", "Remanufactured Carburetor"]),
    "CLUTCH PLATE": ((40, 180), "clutch disc", "connects the engine to the gearbox smoothly",
                     ["Clutch Disc 200 mm", "Clutch Disc 225 mm", "Clutch Disc 240 mm, Heavy Duty",
                      "Clutch Disc 215 mm, Organic"]),
    "COIL SPRING": ((30, 120), "coil spring", "carries the car's weight and smooths bumps",
                    ["Front Coil Spring, Standard", "Rear Coil Spring, Standard",
                     "Front Coil Spring, Lowering", "Rear Coil Spring, Heavy Duty"]),
    "CRANKSHAFT": ((150, 800), "crankshaft", "turns the up-and-down piston motion into rotation",
                   ["Crankshaft, 4-Cylinder", "Crankshaft, 6-Cylinder", "Forged Crankshaft, 4-Cylinder",
                    "Remanufactured Crankshaft"]),
    "CYLINDER HEAD": ((250, 1200), "cylinder head", "seals the top of the engine and holds the valves",
                      ["Cylinder Head, 4-Cylinder, Bare", "Cylinder Head, 4-Cylinder, Complete",
                       "Cylinder Head, V6, Left Bank", "Cylinder Head, V6, Right Bank"]),
    "DISTRIBUTOR": ((50, 250), "distributor", "sends the spark to each cylinder in order",
                    ["Ignition Distributor, Electronic", "Ignition Distributor, Points Type",
                     "Distributor with Cap and Rotor", "Remanufactured Distributor"]),
    "ENGINE BLOCK": ((800, 3500), "engine block", "forms the main body of the engine",
                     ["Short Block, 1.5 L 4-Cylinder", "Short Block, 2.0 L 4-Cylinder",
                      "Bare Engine Block, 2.4 L", "Long Block, 3.5 L V6"]),
    "ENGINE VALVE": ((5, 40), "engine valve", "lets air in and exhaust out of the cylinder",
                     ["Intake Valve, 1.5 L", "Exhaust Valve, 1.5 L", "Intake Valve, 2.0 L", "Exhaust Valve, 2.0 L"]),
    "FUEL INJECTOR": ((30, 200), "fuel injector", "sprays a fine, even mist of fuel",
                      ["Fuel Injector, Port Injection", "Fuel Injector, Direct Injection",
                       "Diesel Fuel Injector", "High-Flow Fuel Injector"]),
    "FUSE BOX": ((40, 250), "fuse box", "protects the car's circuits from overload",
                 ["Engine Bay Fuse Box", "Interior Fuse Box", "Fuse and Relay Box Assembly", "Battery Terminal Fuse Box"]),
    "GAS CAP": ((5, 30), "fuel cap", "seals the fuel tank and stops fuel vapor leaks",
                ["Fuel Tank Cap, Standard", "Locking Fuel Cap with Keys", "Fuel Cap with Tether", "Vented Fuel Cap"]),
    "HEADLIGHTS": ((50, 450), "headlight", "lights the road ahead at night",
                   ["Headlight Assembly, Halogen, Left", "Headlight Assembly, Halogen, Right",
                    "LED Headlight Assembly, Left", "LED Headlight Assembly, Right"]),
    "IDLER ARM": ((20, 90), "idler arm", "supports the steering linkage",
                  ["Idler Arm", "Idler Arm with Bracket", "Heavy-Duty Idler Arm", "Idler Arm Assembly, 4WD"]),
    "IGNITION COIL": ((20, 120), "ignition coil", "makes the high voltage for the spark plugs",
                      ["Ignition Coil, Pencil Type", "Ignition Coil Pack, 4 Outputs",
                       "Ignition Coil, Canister Type", "Ignition Coil with Boot"]),
    "INSTRUMENT CLUSTER": ((100, 600), "instrument cluster", "shows speed, engine speed and warning lights",
                           ["Instrument Cluster, Analog", "Instrument Cluster, Digital",
                            "Instrument Cluster with Tachometer", "Remanufactured Instrument Cluster"]),
    "LEAF SPRING": ((80, 350), "leaf spring", "supports heavy loads on trucks and pickups",
                    ["Rear Leaf Spring, 3-Leaf", "Rear Leaf Spring, 5-Leaf",
                     "Heavy-Duty Leaf Spring, 7-Leaf", "Parabolic Leaf Spring"]),
    "LOWER CONTROL ARM": ((30, 180), "lower control arm", "links the wheel hub to the car body",
                          ["Front Lower Control Arm, Left", "Front Lower Control Arm, Right",
                           "Rear Lower Control Arm, Left", "Rear Lower Control Arm, Right"]),
    "MUFFLER": ((40, 250), "muffler", "lowers exhaust noise",
                ["Muffler, Standard", "Muffler, Performance", "Muffler with Tailpipe", "Universal Muffler 2.25 in"]),
    "OIL FILTER": ((4, 25), "oil filter", "keeps dirt out of the engine oil",
                   ["Oil Filter, Spin-On", "Oil Filter, Cartridge", "High-Mileage Oil Filter", "Oil Filter, Heavy Duty"]),
    "OIL PAN": ((40, 200), "oil pan", "holds the engine oil under the engine",
                ["Engine Oil Pan, Steel", "Engine Oil Pan, Aluminum", "Transmission Oil Pan", "Oil Pan with Gasket"]),
    "OIL PRESSURE SENSOR": ((8, 60), "oil pressure sensor", "warns the driver when oil pressure drops",
                            ["Oil Pressure Switch", "Oil Pressure Sensor, 1-Pin", "Oil Pressure Sensor, 3-Pin",
                             "Oil Pressure Gauge Sender"]),
    "OVERFLOW TANK": ((15, 80), "coolant overflow tank", "holds extra coolant as the engine heats up",
                      ["Coolant Overflow Tank", "Coolant Overflow Tank with Cap", "Coolant Expansion Tank",
                       "Coolant Recovery Bottle"]),
    "OXYGEN SENSOR": ((20, 150), "oxygen sensor", "measures oxygen in the exhaust for the engine computer",
                      ["Oxygen Sensor, Upstream", "Oxygen Sensor, Downstream", "Wideband Air-Fuel Sensor",
                       "Oxygen Sensor, Universal 4-Wire"]),
    "PISTON": ((20, 120), "piston", "moves in the cylinder to make power",
               ["Piston, Standard Size", "Piston, Oversize +0.25 mm", "Piston, Oversize +0.50 mm", "Forged Piston"]),
    "PRESSURE PLATE": ((50, 220), "clutch pressure plate", "clamps the clutch disc to the flywheel",
                       ["Clutch Pressure Plate 200 mm", "Clutch Pressure Plate 225 mm",
                        "Clutch Pressure Plate 240 mm, Heavy Duty", "Clutch Pressure Plate 215 mm"]),
    "RADIATOR": ((70, 350), "radiator", "cools the engine coolant",
                 ["Radiator, Aluminum Core, Manual", "Radiator, Aluminum Core, Automatic",
                  "Radiator, Copper-Brass", "Radiator, 2-Row Performance"]),
    "RADIATOR FAN": ((50, 250), "radiator fan", "pulls air through the radiator in slow traffic",
                     ["Radiator Cooling Fan Assembly", "A/C Condenser Fan", "Dual Radiator Fan Assembly",
                      "Radiator Fan Motor"]),
    "RADIATOR HOSE": ((8, 50), "radiator hose", "carries coolant between the engine and the radiator",
                      ["Upper Radiator Hose", "Lower Radiator Hose", "Radiator Hose Kit", "Silicone Radiator Hose"]),
    "RADIO": ((60, 400), "car radio", "plays the radio and music from your phone",
              ["Car Radio, Single DIN", "Car Radio, Double DIN Touchscreen", "Car Radio with Bluetooth",
               "Android Head Unit 9 in"]),
    "RIM": ((60, 400), "wheel rim", "holds the tire and fits standard wheel nuts",
            ["Alloy Rim 15 in", "Alloy Rim 16 in", "Alloy Rim 17 in", "Steel Rim 15 in"]),
    "SHIFT KNOB": ((8, 60), "shift knob", "gives a firm grip on the gear lever",
                   ["Shift Knob, 5-Speed", "Shift Knob, 6-Speed", "Leather Shift Knob", "Automatic Shift Knob"]),
    "SIDE MIRROR": ((30, 250), "side mirror", "shows the lane beside and behind the car",
                    ["Side Mirror, Manual, Left", "Side Mirror, Manual, Right",
                     "Power Side Mirror, Left", "Power Side Mirror, Right"]),
    "SPARK PLUG": ((3, 25), "spark plug", "lights the fuel for smooth starts",
                   ["Spark Plug, Copper", "Spark Plug, Platinum", "Spark Plug, Iridium", "Spark Plug, Double Platinum"]),
    "SPOILER": ((60, 400), "spoiler", "adds a sporty look and a little rear downforce",
                ["Rear Trunk Spoiler", "Roof Spoiler", "Rear Lip Spoiler", "Rear Wing Spoiler"]),
    "STARTER": ((60, 300), "starter motor", "turns the engine over to start it",
                ["Starter Motor 1.0 kW", "Starter Motor 1.4 kW", "Starter Motor 2.0 kW, Diesel",
                 "Remanufactured Starter Motor"]),
    "TAILLIGHTS": ((40, 350), "tail light", "shows brake and rear lights to other drivers",
                   ["Tail Light Assembly, Left", "Tail Light Assembly, Right", "LED Tail Light, Left",
                    "LED Tail Light, Right"]),
    "THERMOSTAT": ((8, 50), "thermostat", "keeps the engine at the right temperature",
                   ["Thermostat 82C", "Thermostat 88C", "Thermostat with Housing", "Thermostat with Gasket"]),
    "TORQUE CONVERTER": ((150, 700), "torque converter", "connects the engine to the automatic gearbox",
                         ["Torque Converter, 4-Speed Auto", "Torque Converter, 5-Speed Auto",
                          "Torque Converter, 6-Speed Auto", "Remanufactured Torque Converter"]),
    "TRANSMISSION": ((900, 4000), "transmission", "changes gears to send power to the wheels",
                     ["Manual Transmission, 5-Speed", "Automatic Transmission, 4-Speed",
                      "Automatic Transmission, 6-Speed", "CVT Transmission"]),
    "VACUUM BRAKE BOOSTER": ((60, 300), "brake booster", "makes the brake pedal easier to press",
                             ["Brake Booster, Single Diaphragm", "Brake Booster, Dual Diaphragm",
                              "Brake Booster with Master Cylinder", "Remanufactured Brake Booster"]),
    "VALVE LIFTER": ((5, 40), "valve lifter", "moves the valves quietly as the camshaft turns",
                     ["Hydraulic Valve Lifter", "Roller Valve Lifter", "Solid Valve Lifter", "Hydraulic Lash Adjuster"]),
    "WATER PUMP": ((25, 150), "water pump", "moves coolant around the engine",
                   ["Water Pump with Gasket", "Electric Water Pump", "Water Pump with Housing", "Heavy-Duty Water Pump"]),
    "WINDOW REGULATOR": ((25, 150), "window regulator", "raises and lowers the door window",
                         ["Power Window Regulator, Front Left", "Power Window Regulator, Front Right",
                          "Power Window Regulator with Motor", "Manual Window Regulator"]),
}


def style_of(pn):
    for k, (pattern, _) in enumerate(STYLES):
        if re.fullmatch(pattern, pn):
            return k
    raise ValueError(f"part number {pn!r} has no known style")


def shop_price(lo, hi, u):
    """Point u (0..1) in the range, as a shop price ending in .49 or .99, kept inside [lo, hi]."""
    p = lo + u * (hi - lo)
    p = round(p * 2) / 2 - 0.01
    return float(min(max(p, lo), hi))


def fits(rng):
    picks = rng.choice(len(VEHICLES), size=int(rng.integers(1, 4)), replace=False)
    out = []
    for i in sorted(picks):
        make, model, first, last = VEHICLES[i]
        start = int(rng.integers(first, last - 1))
        end = min(last, start + int(rng.integers(2, 7)))
        out.append(f"{make} {model} {start}-{end}")
    return "; ".join(out)


def build(source=SOURCE, seed=SEED):
    rng = np.random.default_rng(seed)
    src = pd.read_csv(source, dtype=str)
    rows = []
    for i, r in enumerate(src.itertuples(index=False)):
        (lo, hi), noun, does, names = PARTS[r.category]
        kind = int(re.search(r"\(type (\d)\)", r.name).group(1)) - 1
        brand, tier = STYLES[style_of(r.part_number)][1][int(rng.integers(0, 3))]
        price = shop_price(lo, hi, rng.uniform(*TIER_SPOT[tier]))
        stock_mean = 120 if price < 30 else 40 if price < 150 else 12 if price < 600 else 4
        stock = 0 if rng.random() < 0.08 else int(min(500, rng.gamma(1.5, stock_mean / 1.5)))
        rows.append({
            "product_id": f"P{i + 1:04d}",
            "part_number": r.part_number,
            "category": r.category,
            "name": names[kind],
            "brand": brand,
            "fits": fits(rng),
            "price_usd": price,
            "stock_quantity": stock,
            "rating": float(np.clip(round(rng.normal(RATING_MEAN[tier], 0.45), 1), 1.0, 5.0)),
            "description": f"{TIER_WORD[tier]} {noun} that {does}, with a {WARRANTY[tier]}-month warranty.",
            "created_at": (FIRST_DAY + timedelta(days=int(rng.integers(0, (LAST_DAY - FIRST_DAY).days + 1)))).isoformat(),
            "data_source": "synthetic (Group 7 demo, not a real shop)",
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def check(cat, classes):
    """Every rule the catalogue must keep. Raises AssertionError with the reason."""
    assert len(cat) == 200, f"{len(cat)} rows, expected 200"
    assert list(cat.columns) == COLUMNS, "columns changed"
    assert not cat.isna().any().any(), "clean catalogue has missing values"
    assert cat.product_id.is_unique and cat.part_number.is_unique and cat.name.is_unique, "duplicates"
    assert cat.part_number.map(fold).is_unique, "two part numbers look the same to OCR (O/0, I/1, S/5, B/8)"
    assert set(cat.category) == set(classes), "categories must be exactly the 50 image classes"
    assert (cat.groupby("category").size() == 4).all(), "need 4 parts per type"
    for c, g in cat.groupby("category"):
        lo, hi = PARTS[c][0]
        assert g.price_usd.between(lo, hi).all(), f"{c}: price outside {lo}-{hi}"
    assert cat.stock_quantity.between(0, 500).all() and cat.rating.between(1, 5).all()
    days = pd.to_datetime(cat.created_at, format="%Y-%m-%d")
    assert days.min() >= pd.Timestamp(FIRST_DAY) and days.max() <= pd.Timestamp(LAST_DAY)
    for pn, brand in zip(cat.part_number, cat.brand):
        assert brand in [b for b, _ in STYLES[style_of(pn)][1]], f"{brand} does not use the style of {pn}"


def main():
    from car_part_retrieval.evaluation import load_data
    classes = sorted(set(load_data("original")["train"]["lab"]))
    cat = build()
    check(cat, classes)
    cat.to_csv(OUT, index=False)

    print(f"Wrote {OUT} ({len(cat)} rows, {cat.brand.nunique()} brands, {cat.category.nunique()} part types)")
    print("\nPrice by part type (USD), a few examples:")
    print(cat.groupby("category").price_usd.agg(["min", "max"]).loc[
        ["OIL FILTER", "SPARK PLUG", "BRAKE PAD", "ALTERNATOR", "ENGINE BLOCK", "TRANSMISSION"]].to_string())
    print(f"\nOut of stock: {(cat.stock_quantity == 0).sum()} parts | rating mean {cat.rating.mean():.2f}")
    print(cat.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
