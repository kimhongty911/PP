"""Check, build and release the web app on this computer. GitHub runs the same checks (.github/workflows/ci.yml).
Type the commands in the folder webapp/.

    python pipeline.py                                  lint + tests + browser tests, then a build
    python pipeline.py --to dev                         ... and put the build on DEV and try it
    python pipeline.py --to uat                         ... DEV first, then UAT
    python pipeline.py --to prod --approved-by "Name"   release the build that passed UAT (never a new one)
    python pipeline.py --start prod                     start the released version and open the browser
    python pipeline.py --stop prod
    python pipeline.py --history                        all runs and the build success rate
    python pipeline.py --one-by-one                     one check after the other, when little memory is free

Every step must pass before the next one starts. A release makes a backup, upgrades the database, starts the new
version and tries it with real questions. If anything fails, the old version and the old data come back.
Each run is written to docs/evidence/pipeline_runs.csv, also the failed ones.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import webbrowser
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from backend import __version__  # first: it also finds the folder code/
from backend.database import Database
from backend.settings import ENVIRONMENTS, load_settings
from car_part_retrieval.label_reader import READER_SIZE

ROOT = Path(__file__).resolve().parents[1]                      # the project folder
HISTORY = ROOT / "docs" / "evidence" / "pipeline_runs.csv"
WRITING = threading.Lock()                                      # the checks run side by side and write to one file
FIELDS = ("run", "started", "step", "result", "seconds", "build", "commit", "detail")
CODE = ("webapp/backend", "code/car_part_retrieval", "code/find_car_part.py", "code/config.yaml",
        "code/requirements.txt", "data/catalogue/real_shop_catalogue.csv", "data/catalogue/part_type_names.csv")
MODELS = ("outputs/clip_adapter/*/adapter.pt", "outputs/clip_adapter/*/config.json",
          "outputs/photo_index/*/gallery_meta.csv", "outputs/photo_index/*/embeddings/train_*",
          "outputs/photo_index/*/embeddings/model.json", "outputs/photo_index/*/catalogue_photos.npz",
          "outputs/senior_vs_ours/thresholds.json", "outputs/typed_search/catalogue_vectors_*.npy",
          f"outputs/label_reader/{READER_SIZE}_*/inference.*", f"outputs/label_reader/{READER_SIZE}_*/characters.txt",
          *(f"outputs/part_detector/{run}/{file}" for run in ("carparts_seg_50ep", "carparts_seg_50ep_rerun")
            for file in ("weights/best.pt", "results.csv")))
DEMO_PHOTO = ROOT / "demo" / "photos" / "2_oil_filter_label.jpg"


class StepFailed(RuntimeError):
    pass


# ---------------------------------------------------------------- checks
def _tool(*args, name):
    """Run one check; its whole output is kept in outputs/tests/<name>.log."""
    done = subprocess.run([sys.executable, "-X", "utf8", "-m", *args], cwd=ROOT, capture_output=True, text=True,  # noqa: S603
                          encoding="utf-8", errors="replace")
    log = ROOT / "outputs" / "tests" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(done.stdout + done.stderr, encoding="utf-8")
    lines = [x.strip() for x in (done.stdout + done.stderr).splitlines() if x.strip()]
    if done.returncode:
        raise StepFailed(f"{lines[-1][:200] if lines else 'no output'} (see {log.relative_to(ROOT)})")
    return lines


def lint():
    _tool("ruff", "check", "webapp", "code", "tests", name="lint")
    average = _tool("radon", "cc", "webapp/backend", "-a", "-s", name="complexity")[-1]
    return f"no findings; {average.lower()}"


def tests(workers=3):
    lines = _tool("pytest", "-q", "-n", str(workers), "--dist", "loadgroup", "-m", "not browser and not models",
                  "--cov", "--cov-report=term", "--cov-fail-under=80", name="tests")
    total = next(x for x in reversed(lines) if x.startswith("TOTAL")).split()[-1]
    return f"{lines[-1].split(' in ')[0]}; coverage {total}"


def browser_tests(workers=2):
    lines = _tool("pytest", "-q", "-n", str(workers), "-m", "browser", "tests/web", name="browser_tests")
    return lines[-1].split(" in ")[0]


# ---------------------------------------------------------------- build
def _commit():
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: S603, S607
    short = git("rev-parse", "--short", "HEAD") or "no git"
    return f"{short} + changes" if git("status", "--porcelain") else short


def _files(patterns):
    for pattern in patterns:
        for p in sorted(ROOT.glob(pattern)):
            for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
                if f.is_file() and "__pycache__" not in f.parts:
                    yield f


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def make_build(folder, with_models=True):
    """One zip with the code and the model files it was tested with, and a check sum of every file."""
    name = f"{__version__}-{datetime.now():%Y%m%d.%H%M%S}"
    folder.mkdir(parents=True, exist_ok=True)
    target, sums = folder / f"car-part-finder-{name}.zip", {}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for f in _files(CODE + (MODELS if with_models else ())):
            path, data = f.relative_to(ROOT).as_posix(), f.read_bytes()
            sums[path] = _sha(data)
            z.writestr(path, data)
        info = {"build": name, "version": __version__, "commit": _commit(), "files": sums}
        z.writestr("BUILD.json", json.dumps(info))
    return target


def unpack(zip_file, folder):
    """Unpack a build and compare every file with its check sum."""
    with zipfile.ZipFile(zip_file) as z:
        z.extractall(folder)
    info = json.loads((folder / "BUILD.json").read_text(encoding="utf-8"))
    bad = [p for p, sha in info["files"].items() if _sha((folder / p).read_bytes()) != sha]
    if bad:
        raise StepFailed(f"damaged files in the build: {', '.join(bad[:3])}")
    return info


# ---------------------------------------------------------------- a running server
class Server:
    """The web app of one environment, in its own process and its own release folder."""

    def __init__(self, env):
        self.env, self.settings = env, load_settings(env)
        self.url = f"http://127.0.0.1:{self.settings.port}"

    @property
    def current_file(self):
        return self.settings.folder / "current.json"

    def current(self):
        return json.loads(self.current_file.read_text(encoding="utf-8")) if self.current_file.exists() else None

    def get(self, path, seconds=60, data=None, headers=None):
        """(status, text) of our own server on this computer."""
        request = urllib.request.Request(self.url + path, data, headers or {})  # noqa: S310
        try:
            with urllib.request.urlopen(request, timeout=seconds) as r:  # noqa: S310
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")
        except OSError:
            return 0, ""

    def manage(self, folder, *args, wait=True, own_window=False):
        # the release folder holds code and models; the data stays in webapp/var/<env>
        env = dict(os.environ, CPF_VAR_DIR=str(self.settings.var_dir),
                   CPF_LISTING_PHOTOS=str(self.settings.listing_photos))
        # builds up to version 1.1.0 have other folder names; going back to one of them must work too
        new = (folder / "webapp" / "backend").exists()
        module, folder = ("backend.manage", folder / "webapp") if new else ("webapp.manage", folder)
        command = [sys.executable, "-X", "utf8", "-m", module, *args, "--env", self.env]
        if wait:
            done = subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True, encoding="utf-8")  # noqa: S603
            if done.returncode:
                raise StepFailed(f"{args[0]}: {(done.stderr or done.stdout).strip().splitlines()[-1][:200]}")
            return done.stdout
        log = self.settings.folder / "logs" / "start.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        # with own_window the server ends together with the window of the person who started it
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" and not own_window else 0
        with log.open("w", encoding="utf-8") as out:
            return subprocess.Popen(command, cwd=folder, env=env, stdout=out, stderr=out, creationflags=flags)  # noqa: S603

    def start(self, folder, seconds=420, own_window=False):
        """Start and wait until every model is loaded."""
        if self.get("/healthz", 3)[0]:
            raise StepFailed(f"port {self.settings.port} is in use already")
        process, end = self.manage(folder, "run", wait=False, own_window=own_window), time.monotonic() + seconds
        while time.monotonic() < end:
            if self.get("/readyz", 5)[0] == 200:
                return process
            if process.poll() is not None:
                raise StepFailed(f"the program stopped at the start (see webapp/var/{self.env}/logs/start.log)")
            time.sleep(0.5)
        raise StepFailed(f"not ready after {seconds} s")

    def stop(self, seconds=40):
        """Ask politely: the running server looks for this file, finishes its requests and ends."""
        if not self.get("/healthz", 3)[0]:
            return
        (self.settings.folder / "stop.request").touch()
        end = time.monotonic() + seconds
        while self.get("/healthz", 3)[0]:
            if time.monotonic() > end:
                raise StepFailed(f"{self.env} does not stop")
            time.sleep(0.3)


def _photo_question(server):
    data, edge = DEMO_PHOTO.read_bytes(), uuid.uuid4().hex
    body = (f'--{edge}\r\nContent-Disposition: form-data; name="photo"; filename="a.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n").encode() + data + f"\r\n--{edge}--\r\n".encode()
    return server.get("/api/v1/search/photo", 120, body, {"Content-Type": f"multipart/form-data; boundary={edge}"})


def smoke_test(server, build):
    """Questions with a known answer, asked to the real running system."""
    def answer(path):
        return json.loads(server.get(path)[1] or "{}")
    health = answer("/healthz")
    checks = {
        "right system and version": (health.get("env"), health.get("version")) == (server.env, build.split("-")[0]),
        "home page": "Find the right car part" in server.get("/")[1],
        "part number": answer("/api/v1/search/text?q=ph-4967").get("route") == "exact part number",
        "part name": answer("/api/v1/search/text?q=car%20battery").get("part_type") == "BATTERY",
        "no match": answer("/api/v1/search/text?q=washing%20machine").get("status") == "NO MATCH",
        "staff pages are closed": server.get("/staff")[0] == 401,
    }
    if DEMO_PHOTO.exists() and not server.settings.fake_models:
        checks["photo with a label"] = json.loads(_photo_question(server)[1] or "{}").get("part_type") == "OIL FILTER"
    bad = [name for name, ok in checks.items() if not ok]
    if bad:
        raise StepFailed(f"smoke test: {', '.join(bad)}")
    return f"{len(checks)} of {len(checks)} smoke checks right"


# ---------------------------------------------------------------- release
def release(env, zip_file, keep=False):
    """Put a build on one environment, or leave everything as it was."""
    server = Server(env)
    settings, before = server.settings, server.current()
    build = zip_file.stem.removeprefix("car-part-finder-")
    folder = settings.folder / "app" / build
    unpack(zip_file, folder)
    server.stop()
    first = not settings.db_path.exists()
    saved = None if first else Database(settings.db_path).backup(settings.backup_dir, settings.backups_kept)
    try:
        server.manage(folder, "setup" if first else "migrate")
        start = time.perf_counter()
        server.start(folder)
        ready = time.perf_counter() - start
        detail = f"{smoke_test(server, build)}, ready after {ready:.0f} s"
    except StepFailed as e:
        raise StepFailed(f"{e}; {_go_back(server, before, saved)}") from e
    current = {"build": build, "at": f"{datetime.now():%Y-%m-%d %H:%M}"}
    server.current_file.write_text(json.dumps(current), encoding="utf-8")
    if not keep:
        server.stop()
    return detail


def _go_back(server, before, saved):
    server.stop()
    if saved:
        Database(server.settings.db_path).restore(saved)
    if not before:
        return "nothing was released"
    server.start(server.settings.folder / "app" / before["build"])
    return f"went back to {before['build']}"


def tested_in_uat(builds):
    """Only the very same zip that passed UAT may go to PROD."""
    current = Server("uat").current()
    file = builds / f"car-part-finder-{current['build']}.zip" if current else None
    if file is None or not file.exists():
        raise StepFailed("no build has passed UAT yet: run  python pipeline.py --to uat")
    return file


# ---------------------------------------------------------------- one run
class Run:
    def __init__(self):
        self.name, self.build, self.commit = f"{datetime.now():%Y%m%d-%H%M%S.%f}"[:-3], "", _commit()

    def step(self, name, work, *args):
        start, result, detail = time.perf_counter(), "passed", ""
        try:
            value = work(*args)
            detail = value if isinstance(value, str) else ""
            return value
        except StepFailed as e:
            result, detail = "FAILED", str(e)
            raise
        finally:
            seconds = round(time.perf_counter() - start, 1)
            print(f"  {result:7} {name:14} {seconds:7.1f} s  {detail}", flush=True)
            self.write(name, result, seconds, detail)

    def write(self, step, result, seconds, detail):
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        with WRITING, HISTORY.open("a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if not f.tell():                                    # an empty file: this row is the first
                w.writerow(FIELDS)
            w.writerow([self.name, f"{datetime.now():%Y-%m-%d %H:%M}", step, result, seconds, self.build, self.commit,
                        detail])


def run_pipeline(to=None, approved_by="", keep=False, one_by_one=False):
    run, builds = Run(), load_settings("dev").var_dir / "builds"
    print(f"Run {run.name}, version {__version__}, commit {run.commit}")
    if to == "prod":
        if not approved_by:
            raise StepFailed('PROD needs a person who agrees: --approved-by "Name"')
        zip_file = run.step("approval", tested_in_uat, builds)
        run.build = zip_file.stem.removeprefix("car-part-finder-")
        run.write("approved", "passed", 0, f"by {approved_by}")
        run.step("release prod", release, "prod", zip_file, keep)
        return
    with ThreadPoolExecutor(1 if one_by_one else 3) as pool:    # three checks side by side
        few = (1,) if one_by_one else ()                        # test programs at the same time
        jobs = [pool.submit(run.step, name, work, *args) for name, work, args in
                (("lint", lint, ()), ("tests", tests, few), ("browser tests", browser_tests, few))]
    for job in jobs:
        job.result()
    zip_file = run.step("build", make_build, builds)
    run.build = zip_file.stem.removeprefix("car-part-finder-")
    print(f"  build {run.build}: {zip_file.stat().st_size / 1e6:.0f} MB, sha256 {_sha(zip_file.read_bytes())[:16]}...")
    for env in ENVIRONMENTS[:ENVIRONMENTS.index(to) + 1] if to else ():
        run.step(f"release {env}", release, env, zip_file, keep and env == to)


def history():
    """Every run once: a run is a success when no step failed."""
    if not HISTORY.exists():
        return "no runs yet"
    runs = {}
    with HISTORY.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            runs.setdefault(r["run"], []).append(r)
    lines = []
    for name, steps in runs.items():
        bad = [s["step"] for s in steps if s["result"] != "passed"]
        result = f"FAILED at {', '.join(bad)}" if bad else "passed"
        lines.append(f"{name}  {result}  ({', '.join(s['step'] for s in steps)})")
    good = sum(" FAILED" not in x for x in lines)
    return "\n".join([*lines, f"{good} of {len(lines)} runs passed ({good / len(lines):.0%})"])


def start(env):
    server = Server(env)
    current = server.current()
    folder = server.settings.folder / "app" / current["build"] if current else ROOT
    if not current and not server.settings.db_path.exists():
        print("First start: making the database ...")
        server.manage(folder, "setup")
    print(f"Starting {env} ({current['build'] if current else 'the working folder'}).")
    print("Loading the AI models takes about a minute ...")
    process = server.start(folder, own_window=True)
    print(f"Ready: {server.url}   (close this window or press Ctrl+C to stop)")
    webbrowser.open(server.url)
    try:
        while process.poll() is None:                           # process.wait() would not hear Ctrl+C on Windows
            time.sleep(0.5)
    except KeyboardInterrupt:
        server.stop()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", choices=ENVIRONMENTS)
    ap.add_argument("--approved-by", default="")
    ap.add_argument("--keep", action="store_true", help="leave the released version running")
    ap.add_argument("--one-by-one", action="store_true", help="one check after the other (needs less memory)")
    ap.add_argument("--start", choices=ENVIRONMENTS)
    ap.add_argument("--stop", choices=ENVIRONMENTS)
    ap.add_argument("--history", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.history:
            print(history())
        elif args.start:
            start(args.start)
        elif args.stop:
            Server(args.stop).stop()
        else:
            run_pipeline(args.to, args.approved_by, args.keep, args.one_by_one)
            print("PASSED")
    except StepFailed as e:
        sys.exit(f"FAILED: {e}")


if __name__ == "__main__":
    main()
