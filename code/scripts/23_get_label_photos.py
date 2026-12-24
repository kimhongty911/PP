"""STEP 23 - REAL label photos from the internet, instead of a partner shop.

We found no partner shop in Phnom Penh. So we use photos that real customers took of the real part
they received (the part, its box, its label) and posted with their review on Amazon.com. They are
in the public dataset Amazon Reviews 2023 (McAuley Lab), the same source as our real catalogue
(step 19). Every photo belongs to one listing of our catalogue, so its true part type and its true
part number are known. These are phone photos: hands, floors, glare, torn boxes, any angle.

Part 1, the index: the review file is 8.73 GB. We read it from the internet block by block, keep
only the photo links of the parts in data/catalogue/real_shop_catalogue.csv, and throw the rest
away. Nothing about the customer is kept (no user id, no name, no review text).
Part 2, the photos: at most --per-part photos of each listing are downloaded.
On 2026-12-22 we stopped part 1 after 215 of the 261 blocks (82% of the file), because the connection
became too slow. The file is not sorted by part (the photos of one part are spread over the whole file),
so leaving out its last 18% does not prefer some parts.

    python scripts/23_get_label_photos.py                 # both parts; run it again to continue
    python scripts/23_get_label_photos.py --part index    # only the index (25 min or more, once)
    python scripts/23_get_label_photos.py --part photos   # only the photos, with the blocks we have

Outputs (git-ignored, not shared: the photos belong to the customers who took them):
    data/raw/label_photos/index.csv            product_id, part_number, category, photo_id, url, year
    data/raw/label_photos/photos/<product_id>_<photo_id>.jpg
"""
import argparse
import csv
import io
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests
from PIL import Image

from car_part_retrieval.config import CATALOGUE, RAW

URL = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/"
       "raw/review_categories/Automotive.jsonl")
OUT = RAW / "label_photos"
BLOCKS = OUT / "index_blocks"
PHOTOS = OUT / "photos"
BLOCK = 32 * 1024 * 1024
TAIL = 2 * 1024 * 1024              # read a bit past the block, to finish its last line
HEADERS = {"User-Agent": "car-part-label-study/1.0"}
FIELDS = ["product_id", "part_number", "category", "photo_id", "url", "year"]
MAX_SIDE = 1600                     # a normal phone photo after upload


def get(url, tries=6, **kw):
    """GET with retries and growing waits (the server sometimes closes long downloads)."""
    for k in range(tries):
        try:
            r = requests.get(url, timeout=90, headers={**HEADERS, **kw.pop("headers", {})}, **kw)
            if r.status_code in (200, 206, 404):
                return r
        except requests.RequestException:
            pass
        time.sleep(2 * 2 ** k)
    raise RuntimeError(f"could not read {url}")


def whole_lines(data, first, block):
    """The lines that START inside this block (the line cut by the block start belongs to the
    block before it, and the line that runs past the end is completed from the tail)."""
    start = 0 if first else data.find(b"\n") + 1
    if not first and start == 0:                               # only the rest of an older line
        return []
    end = data.find(b"\n", block - 1) + 1 if len(data) > block else len(data)
    return data[start:end or len(data)].split(b"\n")


def photo_rows(lines, catalogue):
    """Photo links of the reviews about parts in our catalogue. No customer data is kept."""
    for line in lines:
        if not line or b'"images": []' in line:
            continue
        r = json.loads(line)
        part = catalogue.get(r.get("parent_asin"))
        if part is None:
            continue
        for im in r.get("images") or []:
            url = im.get("large_image_url") or im.get("medium_image_url") or ""
            if "/images/I/" not in url:
                continue
            yield {"product_id": part["product_id"], "part_number": part["part_number"],
                   "category": part["category"], "photo_id": url.split("/images/I/")[1].split(".")[0],
                   "url": url, "year": time.gmtime(r["timestamp"] / 1000).tm_year}


def read_block(k, size, catalogue):
    done = BLOCKS / f"{k:04d}.csv"
    if done.exists():
        return 0
    # start one byte early: if that byte is a newline, the block starts with a whole line
    a = max(k * BLOCK - 1, 0)
    b = min((k + 1) * BLOCK + TAIL, size) - 1
    data = get(URL, headers={"Range": f"bytes={a}-{b}"}).content
    rows = list(photo_rows(whole_lines(data, k == 0, BLOCK + (k > 0)), catalogue))
    tmp = done.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(done)
    return len(rows)


def make_index(workers):
    BLOCKS.mkdir(parents=True, exist_ok=True)
    with open(CATALOGUE / "real_shop_catalogue.csv", encoding="utf-8", newline="") as f:
        catalogue = {r["product_id"]: r for r in csv.DictReader(f)}
    head = requests.head(URL, allow_redirects=True, timeout=60, headers=HEADERS)
    size = int(head.headers["Content-Length"])
    n = -(-size // BLOCK)
    todo = [k for k in range(n) if not (BLOCKS / f"{k:04d}.csv").exists()]
    print(f"Review file {size / 1e9:.2f} GB in {n} blocks, {len(todo)} still to read", flush=True)
    t0, found = time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        for i, job in enumerate(as_completed([pool.submit(read_block, k, size, catalogue) for k in todo]), 1):
            found += job.result()
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} blocks, {found} photos of our parts, {time.time() - t0:.0f} s", flush=True)


def join_blocks():
    """index.csv from every block that is finished."""
    seen, rows, blocks = set(), [], sorted(BLOCKS.glob("*.csv"))
    for block in blocks:
        with open(block, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["photo_id"] not in seen:                  # the same photo in two reviews: once
                    seen.add(r["photo_id"])
                    rows.append(r)
    rows.sort(key=lambda r: (r["product_id"], r["photo_id"]))
    with open(OUT / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(blocks)} blocks: {len(rows)} photos of {len({r['product_id'] for r in rows})} listings "
          f"-> {OUT / 'index.csv'}", flush=True)


def choose(rows, per_part, seed=0):
    """At most per_part photos of each listing, picked at random (so popular parts do not decide)."""
    by_part = {}
    for r in rows:
        by_part.setdefault(r["product_id"], []).append(r)
    rng = random.Random(seed)
    out = []
    for pid in sorted(by_part):
        rs = sorted(by_part[pid], key=lambda r: r["photo_id"])
        rng.shuffle(rs)
        out += rs[:per_part]
    return out


def download_one(r):
    dst = PHOTOS / f"{r['product_id']}_{r['photo_id'].replace('+', 'p').replace('%', '_')}.jpg"
    if dst.exists():
        return "had"
    resp = get(r["url"])
    if resp.status_code != 200:
        return "gone"
    try:
        im = Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception:                                          # noqa: BLE001
        return "broken"
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    tmp = dst.with_suffix(".tmp")
    im.save(tmp, "JPEG", quality=92)                           # saved again: no camera data is kept
    tmp.replace(dst)
    return "new"


def download(per_part, workers):
    PHOTOS.mkdir(parents=True, exist_ok=True)
    with open(OUT / "index.csv", encoding="utf-8", newline="") as f:
        rows = choose(list(csv.DictReader(f)), per_part)
    print(f"{len(rows)} photos chosen (at most {per_part} per listing)", flush=True)
    count, t0 = {}, time.time()
    with ThreadPoolExecutor(workers) as pool:
        for i, res in enumerate(pool.map(download_one, rows), 1):
            count[res] = count.get(res, 0) + 1
            if i % 500 == 0 or i == len(rows):
                print(f"  {i}/{len(rows)} {count} {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["index", "photos", "all"], default="all")
    ap.add_argument("--per-part", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.part in ("index", "all"):
        make_index(args.workers)
    if args.part in ("photos", "all"):
        join_blocks()
        download(args.per_part, args.workers)


if __name__ == "__main__":
    main()
