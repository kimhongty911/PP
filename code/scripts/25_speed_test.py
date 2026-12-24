"""STEP 25 - How fast is the web app? (NFR-01, NFR-03, NFR-10)

Part 1, many parts: a database with 100,000 parts (made from the real catalogue with new part numbers) and
stand-in models, so only OUR code and the database are measured. The meaning search gets random vectors of
the real size (1,024 numbers for each part).
Part 2, real models: the web app runs as its own program with the real catalogue. Real phone photos, real
customer searches and all pages are asked over HTTP, first one by one, then by 4 visitors at the same time.
The program gets a dead proxy, so every try to use the internet would fail (NFR-10).

    python scripts/25_speed_test.py --many-parts      # about 3 minutes
    python scripts/25_speed_test.py --gallery         # some seconds: FAISS alone
    python scripts/25_speed_test.py --real            # about 5 minutes, needs the label photos of step 23

Outputs: outputs/speed/{many_parts.csv, gallery.csv, real.csv}
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "webapp")]

import numpy as np
import pandas as pd

from car_part_retrieval.config import CATALOGUE, OUTPUTS

OUT = OUTPUTS / "speed"
N_PARTS = 100_000


def table(rows):
    """name -> seconds of every try: median, 95% and the slowest."""
    return pd.DataFrame([{"what": name, "tries": len(s), "median_s": np.median(s), "p95_s": np.percentile(s, 95),
                          "slowest_s": max(s)} for name, s in rows.items()])


def times(work, items):
    out = []
    for x in items:
        t = time.perf_counter()
        work(x)
        out.append(time.perf_counter() - t)
    return out


# ------------------------------------------------------------------ part 1: 100,000 parts
class RandomText:
    """Stand-in for BGE-M3 with vectors of the real size."""
    name, threshold = "random vectors", 0.6

    def embed(self, texts):
        v = np.random.default_rng(len(texts)).normal(size=(len(texts), 1024)).astype("float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def many_rows(n):
    """The real parts again and again, each copy with its own part number."""
    from backend.catalogue_files import check_row
    cat = pd.read_csv(CATALOGUE / "real_shop_catalogue.csv", dtype=str).fillna("").to_dict("records")
    types, rng = {r["category"]: 1 for r in cat}, np.random.default_rng(0)
    codes = rng.choice(36 ** 6, size=n, replace=False)
    letters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for i, code in enumerate(codes):
        r = dict(cat[i % len(cat)])
        text = "".join(letters[code // 36 ** k % 36] for k in range(6))
        r["part_number"] = f"{letters[10 + i % 26]}{text}{i % 100:02d}"
        r["product_id"] = f"X{i:09d}"
        yield check_row(r, types)


def many_parts():
    from fastapi.testclient import TestClient

    from car_part_retrieval.hybrid_decision import fold
    from backend.app import create_app
    from backend.catalogue_files import import_rows
    from backend.engines import Engines
    from backend.fake_engines import FakeLabelEngine, FakePhotoEngine, test_photo
    from backend.manage import part_types
    from backend.settings import Settings
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        settings = Settings(var_dir=Path(tmp), fake_models=True, backup_hours=0, photo_searches_per_minute=10**6,
                            text_searches_per_minute=10**6)
        app = create_app(settings, Engines({"photo": FakePhotoEngine, "label": FakeLabelEngine, "text": RandomText}))
        db, seen, rows = app.state.db, set(), []
        for r in many_rows(int(N_PARTS * 1.05)):
            key = fold(r["part_number"])                       # O=0, I=1 ...: some numbers become the same
            if key not in seen and len(rows) < N_PARTS:
                seen.add(key)
                rows.append(r)
        db.migrate()
        start = time.perf_counter()
        with db.writing() as conn:
            part_types(conn)
            import_rows(conn, rows)
        print(f"{len(rows)} parts saved in {time.perf_counter() - start:.0f} s, "
              f"file {settings.db_path.stat().st_size / 1e6:.0f} MB", flush=True)
        numbers = [r["part_number"] for r in rows]
        result = {f"catalogue brought in ({len(rows):,} rows)": [time.perf_counter() - start]}
        with TestClient(app, base_url="http://127.0.0.1") as client:
            start = time.perf_counter()
            app.state.catalogue.prepare()
            result["first start: vectors saved and read"] = [time.perf_counter() - start]
            pick = np.random.default_rng(1).choice(numbers, 20, replace=False).tolist()

            def page(url):
                r = client.get(url)
                assert r.status_code == 200, (url, r.status_code)
            pages = {
                "catalogue, first page": ["/parts"] * 10,
                "catalogue, page 400": ["/parts?page=400"] * 10,
                "catalogue, one type": ["/parts?type=OIL+FILTER", "/parts?type=BATTERY"] * 5,
                "catalogue, words": [f"/parts?q={w}" for w in ("oil+filter", "toyota", "front+brake", "led", "honda+civic")] * 2,
                "catalogue, start of a number": [f"/parts?q={n[:4]}" for n in pick[:10]],
                "one part": [f"/parts/{i}" for i in range(1, 11)],
                "text search: exact number": [f"/search/text?q={n}" for n in pick],
                "text search: number with one mistake": [f"/search/text?q={n[:4]}Z{n[5:]}" for n in pick],
                "text search: words": [f"/search/text?q={w}" for w in ("blue+thing", "for+my+car", "round+rubber+part")] * 3,
                "home page": ["/"] * 10}
            page("/parts")
            page("/search/text?q=warm+up")
            for name, urls in pages.items():
                result[name] = times(page, urls)
                print(f"  {name}: {np.median(result[name]):.3f} s", flush=True)
            label = [f"PART NO. {n}" for n in pick[:2]] + [f"Line {i} of a long label 12345-{i}" for i in range(38)]
            photo = test_photo("OIL FILTER", 0.95, label=label, size=(640, 480))
            noise = test_photo("OIL FILTER", 0.95, label=label[2:], size=(640, 480))
            search = app.state.search
            result["photo search without the models: number on a label of 40 lines"] = times(
                lambda _: search.by_photo(photo), range(5))
            result["photo search without the models: 38 lines, no number of ours"] = times(
                lambda _: search.by_photo(noise), range(5))

        def change(part_id):
            with db.writing() as conn:
                conn.execute("UPDATE part SET stock_quantity = 7 WHERE part_id = ?", (part_id,))
        result["one change saved"] = times(change, range(1, 41))
        copies = []
        result["backup, checked"] = times(lambda _: copies.append(db.backup(Path(tmp) / "copies")), range(1))
        result["backup put back, checked"] = times(db.restore, copies)
        t = table(result)
        OUT.mkdir(parents=True, exist_ok=True)
        t.to_csv(OUT / "many_parts.csv", index=False)
        print(t.round(3).to_string(index=False))


def gallery():
    """How long FAISS needs to compare one photo with all gallery photos."""
    from car_part_retrieval.photo_embeddings import load_split
    from car_part_retrieval.vector_search import VectorIndex
    vectors, labels, _ = load_split("vitl14", "train")
    index = VectorIndex(vectors, labels)
    t = table({f"one photo against {len(labels):,} gallery photos": times(
        lambda v: index.nearest(v, 60), load_split("vitl14", "test")[0][:200])})
    t.to_csv(OUT / "gallery.csv", index=False)
    print((t.set_index("what") * [1, 1000, 1000, 1000]).round(2).to_string(), "(milliseconds)")


# ------------------------------------------------------------------ part 2: real models, over HTTP
class Client:
    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}"
        self.open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def get(self, path):
        with self.open(self.url + path, timeout=300) as r:
            return r.read()

    def photo(self, file):
        edge = uuid.uuid4().hex
        body = (f'--{edge}\r\nContent-Disposition: form-data; name="photo"; filename="a.jpg"\r\n'
                "Content-Type: image/jpeg\r\n\r\n").encode() + Path(file).read_bytes() + f"\r\n--{edge}--\r\n".encode()
        request = urllib.request.Request(self.url + "/api/v1/search/photo", body,
                                         {"Content-Type": f"multipart/form-data; boundary={edge}"})
        with self.open(request, timeout=300) as r:
            return json.loads(r.read())


def wait_ready(client, process, seconds=400):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        assert process.poll() is None, "the web app stopped"
        try:
            if json.loads(client.get("/readyz"))["ready"]:
                return
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError("the models were not loaded in time")


def real(n_photos, port=8055):
    sample = pd.read_csv(OUTPUTS / "label_photos" / "sample.csv")
    photos = sample[sample["half"] == "tuning"].sample(n_photos, random_state=5)["path"].tolist()
    queries = pd.read_csv(CATALOGUE / "real_queries.csv")["query"].sample(60, random_state=5).tolist()
    parts = pd.read_csv(CATALOGUE / "real_shop_catalogue.csv", dtype=str)["part_number"].sample(30, random_state=5)
    dead = "http://127.0.0.1:9"                                # nothing listens there
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        env = {**os.environ, "CPF_VAR_DIR": tmp, "CPF_PORT": str(port), "CPF_PHOTO_SEARCHES_PER_MINUTE": "1000000",
               "CPF_TEXT_SEARCHES_PER_MINUTE": "1000000", "HTTP_PROXY": dead, "HTTPS_PROXY": dead, "NO_PROXY": "127.0.0.1"}
        manage = [sys.executable, "-X", "utf8", "-m", "backend.manage"]
        subprocess.run([*manage, "setup", "--env", "uat"], cwd=ROOT / "webapp", env=env, check=True)
        log = open(OUT / "server.log", "w", encoding="utf-8")  # noqa: SIM115
        start = time.perf_counter()
        process = subprocess.Popen([*manage, "run", "--env", "uat"], cwd=ROOT / "webapp", env=env, stdout=log, stderr=log)
        client = Client(port)
        try:
            wait_ready(client, process)
            result = {"start until all models are ready": [time.perf_counter() - start]}
            print(f"ready after {result['start until all models are ready'][0]:.0f} s", flush=True)
            client.photo(photos[0])                            # the first photo also warms up the files on disk
            result["photo search with label reading"] = times(client.photo, photos)
            print(f"  photo: {np.median(result['photo search with label reading']):.2f} s", flush=True)
            ask = lambda q: client.get("/api/v1/search/text?q=" + urllib.parse.quote(q))    # noqa: E731
            result["text search: words of real customers"] = times(ask, queries)
            result["text search: part numbers"] = times(ask, parts)
            pages = ["/", "/parts", "/parts?q=toyota", "/parts?type=OIL+FILTER", "/parts?page=20", "/parts/5", "/help"]
            result["pages"] = times(client.get, pages * 5)
            with ThreadPoolExecutor(4) as pool:
                result["photo search, 4 visitors at the same time"] = list(
                    pool.map(lambda p: times(client.photo, [p])[0], photos))
            memory = subprocess.run(["powershell", "-NoProfile", "-Command",
                                     "(Get-Process python | Sort-Object WorkingSet64 | Select-Object -Last 1).WorkingSet64"],
                                    capture_output=True, text=True).stdout.strip()
            print(f"largest Python program: {int(memory) / 1e9:.1f} GB", flush=True)
        finally:
            subprocess.run([*manage, "stop", "--env", "uat"], cwd=ROOT / "webapp", env=env)
            process.wait(60)
            log.close()
    t = table(result)
    t.to_csv(OUT / "real.csv", index=False)
    print(t.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--many-parts", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--gallery", action="store_true")
    ap.add_argument("--photos", type=int, default=60)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.many_parts:
        many_parts()
    if args.gallery:
        gallery()
    if args.real:
        real(args.photos)


if __name__ == "__main__":
    main()
