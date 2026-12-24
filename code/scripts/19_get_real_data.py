"""STEP 19 - REAL public data for the three parts that were simulated: the shop catalogue, the
customer searches and the label photos.

We have no partner shop, so we use two large public datasets from a real shop, Amazon.com:
  A. Amazon Reviews 2023 (McAuley Lab, UC San Diego; Hou et al. 2024), the Automotive product
     listings: title, brand, price, star rating, Amazon category path, "details" with the
     Manufacturer Part Number, and links to the product photos.
        -> data/catalogue/real_shop_catalogue.csv
  B. Shopping Queries Dataset (Amazon Science; Reddy et al. 2022, Apache-2.0): 130,652 REAL
     customer searches (English, Spanish, Japanese). For each search, PEOPLE labelled up to 40
     products as Exact / Substitute / Complement / Irrelevant.
        -> data/catalogue/real_queries.csv
  C. The main photo of every catalogue product (real product photos: the part, often its box,
     sometimes the printed part number).
        -> data/raw/amazon_photos/<product_id>.jpg

Which of our 50 part types a listing or a search is about: word rules in
car_part_retrieval/part_types.py. For listings, Amazon's own category path must ALSO agree
(ALLOWED_PATHS below, read off the data). All rules were fixed before any model was run on
this data.

Catalogue (A): a listing is kept when the title rule gives one type, the category path agrees,
it is not a motorcycle part, it has a Manufacturer Part Number (5-24 characters after cleaning,
with a digit) and a main photo. Same part number twice -> the listing with the most ratings.
Then per type the MAX_PER_TYPE listings with the most ratings (popular = what a shop stocks).
Prices are Amazon list prices when the data was collected (2023). Amazon gives no stock count,
so stock_quantity is empty.

Searches (B), English and Spanish:
  in_stock   the search asks for one of our part types. Either the search names the type and at
             least half of its Exact products are that type, or it names no type (e.g. a part
             number like "dg-508"), names nothing else, and at least 80% of 3+ Exact products are
             that type.
  not_stock  the search mentions one of our part words but asks for something else ("oil filter
             wrench", "car battery charger", "nest thermostat"): no type for the search and 60%+
             of its Exact products are not one of our parts. The right answer is No Match.
Everything else (unclear) is left out.

Run:  python scripts/19_get_real_data.py            (downloads ~6.5 GB once, then about 10 min)
      python scripts/19_get_real_data.py --skip-photos
"""
import argparse
import itertools
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from car_part_retrieval.config import CATALOGUE, OUTPUTS, RAW
from car_part_retrieval.hybrid_decision import fold
from car_part_retrieval.part_types import CAR_CONTEXT, blocked_for, mentioned_types, part_type_of

AMAZON = RAW / "amazon_reviews_2023" / "meta_Automotive.jsonl"
AMAZON_URL = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/"
              "raw/meta_categories/meta_Automotive.jsonl")
ESCI = RAW / "esci"
ESCI_URL = "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/"
PHOTOS = RAW / "amazon_photos"
OUT = OUTPUTS / "real_data"
MAX_PER_TYPE = 40
SOURCE = "Amazon Reviews 2023 (McAuley Lab): real Amazon.com listing, data collected in 2023"

# Amazon category path (without the "Automotive" root) that must contain one of these.
ALLOWED_PATHS = {
    "AIR COMPRESSOR": ["Compressors & Parts > Compressors"],
    "ALTERNATOR": ["Alternators & Generators > Alternators", "Heavy Duty Electrical System Parts > Alternators"],
    "BATTERY": ["Batteries & Accessories > Batteries"],
    "BRAKE CALIPER": ["Calipers & Parts > Calipers"],
    "BRAKE PAD": ["Brake System > Brake Pads"],
    "BRAKE ROTOR": ["Brake System > Rotors"],
    "CAMSHAFT": ["Camshafts & Parts > Camshafts"],
    "CARBERATOR": ["Carburetors & Parts > Carburetors"],
    "CLUTCH PLATE": ["Clutches & Parts > Disc Plates", "Transmissions & Parts > Clutch Plates"],
    "COIL SPRING": ["Shocks, Struts & Suspension > Coil Springs"],
    "CRANKSHAFT": ["Engine Parts > Crankshafts"],
    "CYLINDER HEAD": ["Engine Parts > Cylinder Heads"],
    "DISTRIBUTOR": ["Distributors & Parts > Distributors"],
    "ENGINE BLOCK": ["Engines & Engine Parts > Engine Blocks"],
    "ENGINE VALVE": ["Valves & Parts > Valves"],
    "FUEL INJECTOR": ["Fuel Injectors & Parts > Fuel Injectors"],
    "FUSE BOX": ["Fuses & Accessories > Fuse Boxes"],
    "GAS CAP": ["Caps > Fuel Tank Caps"],
    "HEADLIGHTS": ["Headlight Assemblies, Parts & Accessories > Headlight Assemblies"],
    "IDLER ARM": ["Idler Arms & Parts > Idler Arms"],
    "IGNITION COIL": ["Ignition Parts > Coils", "Ignition Parts > Coil Packs"],
    "INSTRUMENT CLUSTER": ["Gauges > Speedometers", "Gauges > Gauge Sets",
                           "Replacement Parts > Lighting & Electrical > Electrical > Gauges"],
    "LEAF SPRING": ["Leaf Springs & Parts > Leaf Springs"],
    "LOWER CONTROL ARM": ["Control Arms & Parts > Control Arms"],
    "MUFFLER": ["Exhaust & Emissions > Mufflers", "Exhaust Systems & Parts > Mufflers"],
    "OIL FILTER": ["Oil Filters & Accessories > Oil Filters", "Heavy Duty Filters > Oil Filters"],
    "OIL PAN": ["Replacement Parts > Engines & Engine Parts > Engine Parts", "Engine Parts > Oil Pans"],
    "OIL PRESSURE SENSOR": ["Switches > Oil Pressure", "Sensors > Oil Pressure"],
    "OVERFLOW TANK": ["Coolant Recovery Kits", "Body & Trim > Body > Reservoirs"],
    "OXYGEN SENSOR": ["Sensors > Oxygen"],
    "PISTON": ["Pistons & Parts > Pistons"],
    "PRESSURE PLATE": ["Clutches & Parts > Pressure Plates"],
    "RADIATOR": ["Engine Cooling & Climate Control > Radiators"],
    "RADIATOR FAN": ["Fans & Parts > Fans", "Radiator Fan Motors"],
    "RADIATOR HOSE": ["Hoses > Radiator"],
    "RADIO": ["Electrical > Radio Accessories", "Car Stereo Receivers"],
    "RIM": ["Tires & Wheels > Wheels"],
    "SHIFT KNOB": ["Shift Boots & Knobs > Knobs", "Replacement Parts > Body & Trim > Body"],
    "SIDE MIRROR": ["Mirrors & Parts > Exterior Mirrors", "Hitch Accessories > Towing Mirrors",
                    "Body & Trim > Body > Mirrors & Parts"],
    "SPARK PLUG": ["Spark Plugs & Wires > Spark Plugs"],
    "SPOILER": ["Spoilers, Wings & Styling Kits > Spoilers", "Replacement Parts > Body & Trim > Body"],
    "STARTER": ["Starters & Parts > Starters", "Heavy Duty Electrical System Parts > Starters"],
    "TAILLIGHTS": ["Brake & Tail Light Assemblies, Parts & Accessories > Tail Light Assemblies"],
    "THERMOSTAT": ["Engine Cooling & Climate Control > Thermostats"],
    "TORQUE CONVERTER": ["Transmission & Drive Train > Torque Converters"],
    "TRANSMISSION": ["Transmissions & Parts > Transmissions", "Automatic Transmissions", "Manual Transmissions"],
    "VACUUM BRAKE BOOSTER": ["Brake System > Power Brake Systems"],
    "VALVE LIFTER": ["Engine Parts > Lifters", "Camshafts & Parts > Followers"],
    "WATER PUMP": ["Engine Cooling & Climate Control > Water Pumps"],
    "WINDOW REGULATOR": ["Window Regulators & Motors"],
}
# a path that is exactly one of these generic leaves must END there (no deeper sub-category)
GENERIC_LEAVES = {"Replacement Parts > Body & Trim > Body", "Replacement Parts > Engines & Engine Parts > Engine Parts",
                  "Replacement Parts > Lighting & Electrical > Electrical > Gauges"}
PN_KEYS = ("Manufacturer Part Number", "Part Number", "OEM Part Number", "Item model number", "Model")
BAD_PN = {"NA", "N/A", "NONE", "DOESNOTAPPLY", "NOTAPPLICABLE", "UNIVERSAL", "NO", "UNKNOWN", "OEM", "NEW"}
# not a part number: a ":" (a spec line), a lower-case word of 4+ letters ("Spoiler1", "1234-Parent")
# or a year range first ("85-95 22R 22RE" is a fit list)
JUNK_PN = re.compile(r":|[a-z]{4,}|^\s*(19|20)?\d{2}\s*-\s*(19|20)?\d{2}\s")
FITS = re.compile(r"\b(?:for|fits?|compatible with)\s+((?:19|20)\d{2}.{3,70}?)(?=[,;(|]|$)", re.I)


# ------------------------------------------------------------------ downloads
def download(url, path):
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}\n   -> {path} (large, once) ...", flush=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(path)


# ------------------------------------------------------------------ A. catalogue
def path_ok(part_type, path):
    allowed = ALLOWED_PATHS[part_type]
    for a in allowed:
        if a in GENERIC_LEAVES:
            if path == a:
                return True
        elif a in path:
            return True
    return False


def clean_pn(details):
    for k in PN_KEYS:
        v = str(details.get(k) or "").strip()
        raw = re.sub(r"[^0-9A-Z]", "", v.upper())   # letters + digits, NO look-alike folding here (fold turns
        if (5 <= len(raw) <= 24 and any(c.isdigit() for c in raw) and raw not in BAD_PN   # O->0, S->5: "UNIVERSAL"
                and not re.fullmatch(r"B0[0-9A-Z]{8}", raw)                                  # would get digits)
                and not JUNK_PN.search(v)):
            return v
    return ""


def main_photo(images):
    for im in images or []:
        if im.get("variant") == "MAIN":
            return im.get("hi_res") or im.get("large") or ""
    return (images[0].get("hi_res") or images[0].get("large") or "") if images else ""


def first_available(details):
    v = str(details.get("Date First Available") or "").strip()
    try:
        return datetime.strptime(v, "%B %d, %Y").date().isoformat()
    except ValueError:
        return ""


def _listing_rows(lines):
    out = []
    for line in lines:
        try:
            it = json.loads(line)
        except ValueError:
            continue
        title = (it.get("title") or "").strip()
        t = part_type_of(title)
        if not t:
            continue
        cats = it.get("categories") or []
        path = " > ".join(cats[1:])
        if path.startswith("Motorcycle") or not path_ok(t, path):
            continue
        details = it.get("details") or {}
        pn, photo = clean_pn(details), main_photo(it.get("images"))
        if not pn or not photo:
            continue
        feats = [str(x) for x in (it.get("features") or []) if str(x).strip()]
        desc = feats[0] if feats else " ".join(str(x) for x in (it.get("description") or []))
        fits = FITS.search(title)
        price = it.get("price")
        out.append({"product_id": it.get("parent_asin", ""), "part_number": pn, "category": t, "name": title,
                    "brand": str(details.get("Brand") or it.get("store") or "").strip(),
                    "fits": fits.group(1).strip() if fits else "",
                    "price_usd": f"{float(price):.2f}" if isinstance(price, (int, float)) else "",
                    "stock_quantity": "", "rating": it.get("average_rating") or "",
                    "n_ratings": int(it.get("rating_number") or 0),
                    "description": " ".join(desc.split())[:240], "created_at": first_available(details),
                    "data_source": SOURCE, "amazon_category": path, "image_url": photo})
    return out


def _chunks(f, n=4000):
    while batch := list(itertools.islice(f, n)):
        yield batch


def build_catalogue():
    download(AMAZON_URL, AMAZON)
    t0 = time.time()
    rows = []
    with open(AMAZON, encoding="utf-8") as f, Pool(8) as pool:
        for res in pool.imap_unordered(_listing_rows, _chunks(f)):
            rows.extend(res)
    cand = pd.DataFrame(rows)
    print(f"Listings that pass the rules: {len(cand):,} ({time.time() - t0:.0f} s)")
    cand["key"] = cand["part_number"].map(fold)
    cand = cand.sort_values(["n_ratings", "product_id"], ascending=[False, True])
    cand = cand.drop_duplicates("key")                       # one listing per part number (most ratings)
    cat = (cand.groupby("category", group_keys=False).head(MAX_PER_TYPE)
           .sort_values(["category", "n_ratings"], ascending=[True, False]).drop(columns="key"))
    cat.to_csv(CATALOGUE / "real_shop_catalogue.csv", index=False)
    counts = cand.groupby("category").size().rename("listings passing the rules").to_frame()
    counts["in catalogue"] = cat.groupby("category").size()
    counts["with price"] = cat[cat["price_usd"] != ""].groupby("category").size()
    counts = counts.fillna(0).astype(int).sort_index()
    OUT.mkdir(parents=True, exist_ok=True)
    counts.to_csv(OUT / "catalogue_counts.csv")
    print(f"Wrote {CATALOGUE / 'real_shop_catalogue.csv'}: {len(cat)} real listings, "
          f"{cat['category'].nunique()} part types, {int((cat['price_usd'] != '').sum())} with a price")
    return cat


# ------------------------------------------------------------------ B. searches
def build_queries():
    for f in ("shopping_queries_dataset_examples.parquet", "shopping_queries_dataset_products.parquet"):
        download(ESCI_URL + f, ESCI / f)
    import duckdb
    from car_part_retrieval.part_types import RULES, RULES_ES
    ex, pr = (str(ESCI / f"shopping_queries_dataset_{k}.parquet") for k in ("examples", "products"))
    def re2(pattern):        # duckdb's regex (RE2) has no look-ahead / look-behind. The SQL is only a
        return re.sub(r"\(\?<?[!=][^()]*\)", "", pattern)   # pre-filter, so dropping them is safe (wider)
    broad_en = "|".join(f"({re2(a)})" for a, _ in RULES.values())
    broad_es = "|".join(f"({re2(a)})" for a in RULES_ES.values())
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")              # fewer threads = less memory
    con.execute("PRAGMA memory_limit='3GB'")
    df = con.execute(f"""
        WITH e AS (SELECT query_id, query, product_id, product_locale AS loc, esci_label AS lab, split
                   FROM '{ex}' WHERE product_locale IN ('us', 'es')),
             p AS (SELECT product_id, product_locale AS loc, product_title AS title FROM '{pr}'
                   WHERE product_locale IN ('us', 'es')),
             j AS (SELECT e.*, p.title FROM e JOIN p USING (product_id, loc)),
             hit AS (SELECT DISTINCT query_id FROM j WHERE
                     (loc = 'us' AND (regexp_matches(lower(query), ?) OR (lab = 'E' AND regexp_matches(lower(title), ?))))
                  OR (loc = 'es' AND (regexp_matches(lower(query), ?) OR (lab = 'E' AND regexp_matches(lower(title), ?)))))
        SELECT j.* FROM j JOIN hit USING (query_id)
        ORDER BY query_id, product_id""", [broad_en, broad_en, broad_es, broad_en]).df()   # fixed order: same ties every run
    for c in ("query", "title", "product_id"):
        df[c] = df[c].fillna("")
    lang = {"us": "en", "es": "es"}
    car = re.compile(r"\b(car|cars|truck|trucks|vehicle|auto|automotive|engine|suv|coche|carro)\b|" + CAR_CONTEXT[
        CAR_CONTEXT.index("toyota"):])
    df["t_type"] = [(part_type_of(t, "es") or part_type_of(t)) if l == "es" else part_type_of(t)
                    for t, l in zip(df["title"], df["loc"])]
    q = df.drop_duplicates("query_id")[["query_id", "query", "loc", "split"]].set_index("query_id")
    q["q_type"] = [part_type_of(x, lang[l]) or "" for x, l in zip(q["query"], q["loc"])]
    q["q_mentions"] = [",".join(mentioned_types(x, lang[l])) for x, l in zip(q["query"], q["loc"])]
    e = df[df["lab"] == "E"]
    g = e.groupby("query_id")
    q["n_exact"] = g.size()
    q["exact_type"] = g["t_type"].agg(lambda s: s.fillna("NONE").value_counts().idxmax())
    q["exact_share"] = g["t_type"].agg(lambda s: s.fillna("NONE").value_counts(normalize=True).max())
    q["example_exact_titles"] = g["title"].agg(lambda s: " || ".join(x[:90] for x in s.head(2)))
    q = q.fillna({"n_exact": 0, "exact_type": "NONE", "exact_share": 0.0, "example_exact_titles": ""})

    def kind(r):
        if r.exact_type != "NONE":
            if r.q_type == r.exact_type and r.exact_share >= 0.5 and r.n_exact >= 2:
                return "in_stock"
            if (r.q_type == "" and r.exact_share >= 0.8 and r.n_exact >= 3
                    and r.q_mentions in ("", r.exact_type)                       # names nothing else
                    and not blocked_for(r["query"], r.exact_type, lang[r["loc"]])):
                return "in_stock"
            return ""
        if r.exact_share >= 0.6 and r.n_exact >= 2 and r.q_type == "" and r.q_mentions and "," not in r.q_mentions:
            return "not_stock"
        return ""

    q["kind"] = q.apply(kind, axis=1)
    q = q[q["kind"] != ""].reset_index()
    out = pd.DataFrame({
        "query_id": q["query_id"], "query": q["query"], "language": q["loc"].map(lang), "kind": q["kind"],
        "category": np.where(q["kind"] == "in_stock", q["exact_type"], ""),
        "query_names_type": q["q_type"] != "", "mentions": q["q_mentions"],
        "car_words": [bool(car.search(x.lower())) for x in q["query"]],
        "n_exact_products": q["n_exact"].astype(int), "exact_share": q["exact_share"].round(2),
        "esci_split": q["split"], "example_exact_titles": q["example_exact_titles"],
        "data_source": "Shopping Queries Dataset (Amazon Science, 2022): real Amazon.com customer search"})
    out = out.sort_values(["kind", "category", "query"]).reset_index(drop=True)
    out.to_csv(CATALOGUE / "real_queries.csv", index=False)
    print(f"Wrote {CATALOGUE / 'real_queries.csv'}: "
          + ", ".join(f"{k} {n}" for k, n in out.groupby(['kind', 'language']).size().items()))
    return out


# ------------------------------------------------------------------ C. photos
def _get(args):
    url, path = args
    if path.exists():
        return True
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "car-part-retrieval-student-project"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            path.write_bytes(data)
            return True
        except Exception:                                      # noqa: BLE001
            time.sleep(1 + attempt)
    return False


def get_photos(cat):
    PHOTOS.mkdir(parents=True, exist_ok=True)
    jobs = [(u, PHOTOS / f"{pid}.jpg") for pid, u in zip(cat["product_id"], cat["image_url"])]
    with ThreadPoolExecutor(6) as ex:
        ok = list(ex.map(_get, jobs))
    print(f"Photos: {sum(ok)} of {len(jobs)} in {PHOTOS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-catalogue", action="store_true")
    ap.add_argument("--skip-queries", action="store_true")
    ap.add_argument("--skip-photos", action="store_true")
    args = ap.parse_args()
    CATALOGUE.mkdir(parents=True, exist_ok=True)
    cat = None if args.skip_catalogue else build_catalogue()
    if not args.skip_queries:
        build_queries()
    if not args.skip_photos:
        get_photos(cat if cat is not None else pd.read_csv(CATALOGUE / "real_shop_catalogue.csv", dtype=str))


if __name__ == "__main__":
    main()
