"""Reading the text on a part, its box or its label with PP-OCRv6. Two ways to run the same models:

  load_reader() + read_image()   The official ONNX files with ONNX Runtime: 0.7 s per photo on our CPU, 1 GB.
                                 Used by the web app, find_car_part.py and scripts/24.
  build_ocr() + read_text()      The PaddleOCR package: 15-17 s per photo on the same CPU. It sometimes
                                 crashes the whole process on Windows (segmentation fault). Used by the
                                 older steps 04, 15 and 21, so that their results can be repeated.

ocr_many() reads many photos with PaddleOCR safely: each worker is its own process that appends every
result to a .jsonl file at once; a crashed worker is started again and skips what is done. A photo that
crashes OCR twice in a row is recorded as "no text read" (failed=True).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from .config import OUTPUTS

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

READER = OUTPUTS / "label_reader"
READER_SIZE = "small"                                      # reads our label photos as well as "medium", 3x faster
MAX_SIDE = 1600                                            # a normal phone photo after upload
BOTH_WAYS = True                                           # read hard lines a second time, turned by 180 degrees
SURE = 0.90                                                # a line above this confidence is not read again
# the exact version of each official model (huggingface.co/PaddlePaddle/PP-OCRv6_<name>_onnx)
REVISIONS = {"small_det": "28fe5895c24fd108c19eb3e8479f4ab385fbfc62",
             "small_rec": "b8f84f0b80c529de40b4fbb3544b84fa7233a513",
             "medium_det": "61323801669c338b7891481ec7bac61ce31b576a",
             "medium_rec": "50c7eacafc52fa7bcf4194e8cd08e46f8558504b"}


# ------------------------------------------------------------------ the reader we use (ONNX Runtime)
def get_reader_files(size=READER_SIZE):
    """Download the two model files once (medium 139 MB, small 31 MB). After that no internet is needed."""
    from huggingface_hub import snapshot_download
    for name in (f"{size}_det", f"{size}_rec"):
        if not (READER / name / "inference.onnx").exists():
            snapshot_download(f"PaddlePaddle/PP-OCRv6_{name}_onnx", revision=REVISIONS[name],
                              local_dir=READER / name, allow_patterns=["inference.*"])


def _official_settings(folder):
    import yaml
    text = (folder / "inference.yml").read_text(encoding="utf-8")
    return yaml.load(text, Loader=yaml.BaseLoader)["PostProcess"]    # noqa: S506 (makes only text, lists, dicts)


def _character_file(folder):
    """The official model lists its 18,708 characters in inference.yml; the reader wants one per line."""
    file = folder / "characters.txt"
    if not file.exists():
        letters = _official_settings(folder)["character_dict"]
        file.write_text("\n".join(letters) + "\n", encoding="utf-8", newline="\n")
    return file


def load_reader(size=READER_SIZE, threads=8):
    """PP-OCRv6 with the settings that come with the official models."""
    from rapidocr import OCRVersion, RapidOCR
    det, rec = READER / f"{size}_det", READER / f"{size}_rec"
    if not (det / "inference.onnx").exists() or not (rec / "inference.onnx").exists():
        raise FileNotFoundError(f"Label reader files not found in {READER}. "
                                "Run once: python scripts/24_label_photo_test.py --get-models")
    find = _official_settings(det)
    return RapidOCR(params={
        "Global.log_level": "error", "Global.use_cls": False, "Global.text_score": 0.0,
        "Det.ocr_version": OCRVersion.PPOCRV6, "Det.model_path": str(det / "inference.onnx"),
        "Det.mean": [0.485, 0.456, 0.406], "Det.std": [0.229, 0.224, 0.225], "Det.use_dilation": False,
        "Det.thresh": float(find["thresh"]), "Det.box_thresh": float(find["box_thresh"]),
        "Det.unclip_ratio": float(find["unclip_ratio"]),
        "Rec.ocr_version": OCRVersion.PPOCRV6, "Rec.model_path": str(rec / "inference.onnx"),
        "Rec.rec_keys_path": str(_character_file(rec)),
        "EngineConfig.onnxruntime.intra_op_num_threads": threads})


def read_boxes(reader, image, both_ways=BOTH_WAYS):
    """[(text, confidence, four corners), ...] of a PIL photo, from top to bottom."""
    photo = image.convert("RGB")
    photo.thumbnail((MAX_SIDE, MAX_SIDE))
    photo = np.ascontiguousarray(np.asarray(photo)[:, :, ::-1])                # RGB -> BGR
    found = reader(photo)
    if not found.txts:
        return []
    texts = list(zip(map(str, found.txts), map(float, found.scores), strict=True))
    if both_ways:
        texts = _read_turned(reader, photo, texts, found.boxes)
    return [(text, conf, np.asarray(box, dtype=float).round(1).tolist())
            for (text, conf), box in zip(texts, found.boxes, strict=True)]


def _read_turned(reader, photo, texts, boxes):
    """A box can lie upside down in the photo. Every line that was hard to read is read a second time,
    turned by half a turn, and the more certain reading is kept."""
    from rapidocr.utils.process_img import get_rotate_crop_image
    hard = [i for i, (_, conf) in enumerate(texts) if conf < SURE]
    if hard:
        lines = [np.ascontiguousarray(np.rot90(get_rotate_crop_image(photo, np.float32(boxes[i])), 2)) for i in hard]
        again = reader.recognize_txt(lines)
        for i, text, conf in zip(hard, again.txts, again.scores, strict=True):
            if conf > texts[i][1]:
                texts[i] = (str(text), float(conf))
    return texts


def read_image(reader, image):
    """[(text, confidence), ...] of a PIL photo."""
    return [(text, conf) for text, conf, _ in read_boxes(reader, image)]


def _open_reader(size, threads, both_ways):
    global _READER                                                             # one reader per process
    _READER = load_reader(size, threads), both_ways


def _read_file(path):
    from PIL import Image, ImageOps
    try:
        with Image.open(path) as photo:
            return path, read_boxes(_READER[0], ImageOps.exif_transpose(photo), _READER[1])
    except OSError:                                                            # not a readable photo
        return path, []


def read_many(paths, out_file, size=READER_SIZE, both_ways=BOTH_WAYS, workers=3, threads=8):
    """{path: [(text, confidence, corners), ...]}. Each result is saved at once, so a stopped run continues."""
    from concurrent.futures import ProcessPoolExecutor
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["path"]: r["texts"] for r in _done(out)}
    paths = [str(p) for p in paths]
    todo = [p for p in paths if p not in done]
    if todo:
        with ProcessPoolExecutor(min(workers, len(todo)), initializer=_open_reader,
                                 initargs=(size, threads, both_ways)) as pool, out.open("a", encoding="utf-8") as f:
            f.write("\n")                                                      # after a line that was cut off
            for i, (path, texts) in enumerate(pool.map(_read_file, todo), 1):
                done[path] = texts
                f.write(json.dumps({"path": path, "texts": texts}, ensure_ascii=False) + "\n")
                f.flush()
                if i % 200 == 0 or i == len(todo):
                    print(f"  read {i}/{len(todo)} photos", flush=True)
    return {p: [tuple(x) for x in done[p]] for p in paths}


# ------------------------------------------------------------------ PaddleOCR (older steps)
def build_ocr(lang="en"):
    """enable_mkldnn=False avoids a crash seen on Windows CPU
    ("ConvertPirAttribute2RuntimeAttribute not support ...")."""
    from paddleocr import PaddleOCR
    base = dict(lang=lang, use_doc_orientation_classify=False,
                use_doc_unwarping=False, use_textline_orientation=False)
    for extra in ({"enable_mkldnn": False}, {}):          # PaddleOCR 3.x
        try:
            return PaddleOCR(**base, **extra)
        except (TypeError, ValueError):
            continue
    return PaddleOCR(lang=lang, use_angle_cls=True)        # older 2.x


def read_text(ocr, path):
    """Return a list of (text, confidence). Works with PaddleOCR 3.x and 2.x."""
    items = []
    if hasattr(ocr, "predict"):                            # 3.x
        for res in ocr.predict(str(path)):
            for t, s in zip(res["rec_texts"], res["rec_scores"], strict=True):
                items.append((str(t), float(s)))
    else:                                                  # 2.x
        for page in ocr.ocr(str(path), cls=True) or []:
            for line in page or []:
                _, (t, s) = line
                items.append((str(t), float(s)))
    return items


# ------------------------------------------------------------------ many photos, crash-safe
def _done(out_file):
    """Every finished photo in the file. A line that was cut off when a run was stopped is skipped."""
    p, rows = Path(out_file), []
    for line in p.read_text(encoding="utf-8").split("\n") if p.exists() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _worker(list_file, out_file):
    done = {r["path"] for r in _done(out_file)}
    todo = [x for x in Path(list_file).read_text(encoding="utf-8").splitlines() if x and x not in done]
    if not todo:
        return
    ocr = build_ocr()
    with Path(out_file).open("a", encoding="utf-8") as f:
        for path in todo:
            f.write(json.dumps({"path": path, "texts": read_text(ocr, path)}) + "\n")
            f.flush()


def ocr_many(paths, work_dir, workers=4, threads=4):
    """{path: {"texts": [(text, conf), ...], "failed": bool}} for every path."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    paths = [str(p) for p in paths]
    jobs = []
    for k in range(workers):
        chunk = paths[k::workers]
        lst, out = work / f"part_{k}.txt", work / f"part_{k}.jsonl"
        lst.write_text("\n".join(chunk), encoding="utf-8")
        jobs.append((chunk, lst, out))
    def left(chunk, out):                                   # photos of this chunk not read yet, in order
        done = {r["path"] for r in _done(out)}
        return [x for x in chunk if x not in done]

    stuck = [0] * workers
    while True:
        running = []
        for k, (chunk, lst, out) in enumerate(jobs):
            todo = left(chunk, out)
            if todo:
                running.append((k, len(todo), subprocess.Popen(
                    [sys.executable, "-m", "car_part_retrieval.label_reader", "--ocr-worker", str(lst), str(out)],
                    cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))
        if not running:
            break
        for k, before, proc in running:
            proc.wait()
            chunk, lst, out = jobs[k]
            todo = left(chunk, out)
            stuck[k] = stuck[k] + 1 if len(todo) == before else 0
            if todo and stuck[k] >= 2:                     # the same photo crashed OCR twice: skip it
                with out.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"path": todo[0], "texts": [], "failed": True}) + "\n")
                stuck[k] = 0
                todo = todo[1:]
            if todo:
                print(f"  OCR worker {k} stopped with {len(todo)} of {len(chunk)} photos left; starting it again",
                      flush=True)
    res = {}
    for _, _, out in jobs:
        for r in _done(out):
            res[r["path"]] = {"texts": [tuple(x) for x in r["texts"]], "failed": bool(r.get("failed"))}
    return {p: res[p] for p in paths}


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--ocr-worker":
        _worker(sys.argv[2], sys.argv[3])
