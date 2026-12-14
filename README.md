# Car Part Retrieval - Group 7 (Applied ML, RUPP)

Hands-on code to run each technology of the existing (senior) pipeline on its own:
YOLOv8 -> CLIP + FAISS -> PaddleOCR -> BGE-M3 + FAISS, plus the data-quality
checks and the "No Match" rejection test.

Steps 10-14 then improve on the senior project and measure every version the same way:
a small adapter on top of CLIP, a No Match threshold tuned on validation data, a
"part number first" hybrid rule, photo tips, bad-photo tests and a real street-photo test.

Headline (185 clean test photos, both on the senior's CLIP model ViT-L/14): Recall@1 0.849 -> **0.978**,
wrong answers 14.2% -> **0%**, and parts the shop does not stock now get "No Match"
(their system answers 100% of them). All results: **[docs/RESULTS.md](docs/RESULTS.md)**.

## Quick start

```bash
python tests/test_fusion.py                        # quick check (needs only the Setup below)
# the demo needs the Kaggle data and steps 03, 09, 10, 11, 12 run once (see Run order):
python demo.py demo_images/your_photo.jpg          # answer, or "No Match" + photo tips
```

## Project structure

```
car-part-retrieval/
├── README.md
├── requirements.txt
├── config.yaml                 # tuned thresholds: no_match_threshold (v1, step 08),
│                               #   adapter_threshold (v2, step 12)
├── demo.py                     # photo in -> part out, or "No Match" + photo tips
├── demo_images/                # put your own test photos here (not shared on GitHub)
├── docs/
│   └── RESULTS.md              # all results: senior vs ours, bad photos, real photos
├── src/
│   ├── config.py               # paths + model names (edit here)
│   ├── utils.py                # shared helpers (image listing, part-number regex)
│   ├── no_match.py             # load_threshold() + is_no_match(score)
│   ├── embed.py                # load CLIP, embed images, load/save embeddings per split
│   ├── evalkit.py              # ONE test protocol for every version (Recall, FAR, CRR, folds)
│   ├── adapter.py              # small residual adapter on frozen CLIP (train / apply / save)
│   ├── senior_rules.py         # the senior project's rules, copied so we can measure them
│   ├── ocr.py                  # PaddleOCR helpers (used by step 04 and demo --ocr)
│   ├── fusion.py               # hybrid decision: exact part number -> close number -> image -> No Match
│   ├── detect.py               # optional YOLOv8 crop (no confident box -> whole photo)
│   └── quality.py              # photo tips on No Match (dark / bright / blurry / small)
├── scripts/
│   ├── 00_prepare_data.py      # download Ultralytics set, check Kaggle set
│   ├── 01_yolo_train.py        # YOLOv8: fine-tune on car (body) parts
│   ├── 02_yolo_detect_crop.py  # YOLOv8: detect + crop (keeps full image as fallback)
│   ├── 03_clip_faiss.py        # CLIP embeddings + FAISS + Recall@1/5 (also SAVES embeddings)
│   ├── 04_paddleocr.py         # PaddleOCR + part-number candidates
│   ├── 05_bge_m3_search.py     # BGE-M3 text search + exact part-number match
│   ├── 06_check_clean_data.py  # broken / tiny / duplicate / leakage audit
│   ├── 07_explore_data.py      # counts, contact sheets, near-copy pairs
│   ├── 08_no_match.py          # "No Match" test: hide 5 classes, tune t on A, report on B
│   ├── 09_clean_test_ids.py    # list test images with no near-duplicate in train
│   ├── 10_embed_splits.py      # embed train/valid/test once (any CLIP model)
│   ├── 11_adapter.py           # train the adapter (tuned on valid, tested once)
│   ├── 12_compare.py           # senior rules vs v1 vs v2: same images, same No Match test
│   ├── 13_robustness.py        # 12 photo conditions: dark, blurry, angled, cluttered, ...
│   ├── 14_real_photos.py       # real street photos (carparts-seg crops) or your own folder
│   ├── 15_hybrid_test.py       # image-only vs hybrid on photos with printed labels (simulated)
│   └── count_data.py           # Member 1 dataset count + outputs/member1/labels.csv
├── tests/
│   ├── test_utils.py           # part-number helpers + No Match rule
│   ├── test_fusion.py          # hybrid decision, part-number matching, photo tips, senior regex
│   └── test_eval.py            # Recall / FAR / threshold helpers, adapter, senior score
├── data/
│   ├── raw/                    # downloaded datasets (git-ignored)
│   │   ├── kaggle_50_car_parts/   <- you put the Kaggle set here (train/valid/test)
│   │   └── carparts-seg/          <- Ultralytics set (downloaded by step 00)
│   ├── processed/crops/        # YOLO crops (created by step 02)
│   ├── processed/real_crops/   # real street-photo crops (created by step 14)
│   ├── processed/label_photos/ # test photos with a printed label pasted on (created by step 15)
│   ├── catalogue/catalogue_template.csv   # example catalogue (fictional rows)
│   ├── catalogue/demo_catalogue.csv       # 200 MADE-UP numbers, 4 per class + category (step 15)
│   ├── clean_test_ids.csv      # clean test subset (created by step 09)
│   ├── clean_test_ids_097.csv  # stricter 0.97 version (Progress 4 robustness check)
│   └── clean_valid_ids.csv     # clean valid subset, same rule (created by src/evalkit.py)
└── outputs/                    # results (git-ignored): yolo/ clip_faiss/ ocr/ bge_m3/
                                #   data_check/ data_explore/ no_match/ member1/
                                #   adapter/ compare/ robustness/ real_photos/ hybrid/ demo/
```

## Setup (once)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Use Python 3.10-3.12. If installs conflict, create a separate environment for PaddleOCR.
Training YOLOv8 is slow on CPU: use Google Colab (free GPU) for step 01.

Before step 0, download "50 Types of Car Parts" from Kaggle and unzip it into
`data/raw/kaggle_50_car_parts/` (train / valid / test folders inside).

## Run order

The number in each file name is just an ID, **not** a strict 0->14 pipeline: steps
08 and 09 need the embeddings that step 03 saves, and step 07 part B needs step 03's
`results.csv`. A sensible order is:

**A. Data prep and checks**

| Step | Command | What you get |
|---|---|---|
| 00 | `python scripts/00_prepare_data.py` | Downloads Ultralytics set; checks Kaggle folder |
| count | `python scripts/count_data.py` | `outputs/member1/labels.csv` + report-count checks |
| 06 | `python scripts/06_check_clean_data.py` | broken/tiny/duplicate/leakage report (`--fix` to quarantine) |

**B. YOLOv8 detector (optional on this data; see notes)**

| Step | Command | What you get |
|---|---|---|
| 01 | `python scripts/01_yolo_train.py --epochs 20` | `outputs/yolo/carparts_seg/weights/best.pt` |
| 02 | `python scripts/02_yolo_detect_crop.py --limit 100` | crops + `outputs/yolo/detections.csv` |

**C. Image retrieval (the strong baseline)**

| Step | Command | What you get |
|---|---|---|
| 03 | `python scripts/03_clip_faiss.py` | Recall@1/5, `examples.png`, FAISS index, **saved embeddings** |
| 07 | `python scripts/07_explore_data.py` | class counts, overview sheets, near-copy pairs (part B needs 03) |

**D. "No Match" rejection test (needs 03's embeddings)**

| Step | Command | What you get |
|---|---|---|
| 09 | `python scripts/09_clean_test_ids.py` | `data/clean_test_ids.csv` (test images with no near-duplicate in train) |
| 08 | `python scripts/08_no_match.py --clean-ids data/clean_test_ids.csv` | FAR / CRR / threshold t, written to `config.yaml` |

**E. Text path**

| Step | Command | What you get |
|---|---|---|
| 04 | `python scripts/04_paddleocr.py --limit 50` | `outputs/ocr/ocr_results.csv` |
| 05 | `python scripts/05_bge_m3_search.py --query "front brake pads"` | top matches + exact-match check |

**F. Better than the senior project (needs 03 and 09)**

| Step | Command | What you get | Time (CPU) |
|---|---|---|---|
| 10 | `python scripts/10_embed_splits.py` | adds the VALID embeddings (tuning data) | 1 min |
| 11 | `python scripts/11_adapter.py` | `outputs/adapter/original/adapter.pt` + tuning and test tables | 6 min |
| 12 | `python scripts/12_compare.py` | `outputs/compare/summary.csv`; writes `adapter_threshold` to `config.yaml` | 5 min |
| 13 | `python scripts/13_robustness.py` | `outputs/robustness/` table + 2 charts | 5 min |
| 14 | `python scripts/14_real_photos.py` | `outputs/real_photos/summary.csv` + example sheets | 10 min first run |
| 15 | `python scripts/15_hybrid_test.py` | `outputs/hybrid/summary.csv`: image-only vs hybrid (simulated labels) | 15 min first run |
| demo | `python demo.py demo_images/photo.jpg` | answer or No Match + tips, `outputs/demo/demo_result.png` | seconds |

Optional, the senior's CLIP size (ViT-L/14). Slow on CPU (about 1 hour to embed), better results:
```bash
python scripts/10_embed_splits.py --tag vitl14 --model ViT-L-14-quickgelu --pretrained openai --batch-size 32
python scripts/11_adapter.py --tag vitl14
python scripts/12_compare.py                    # adds the ViT-L/14 rows automatically
python scripts/13_robustness.py --with-vitl14   # about 30 min the first time
python scripts/14_real_photos.py --tag vitl14   # about 30 min the first time
python demo.py demo_images/photo.jpg --tag vitl14
```

Useful extras:
```bash
python scripts/03_clip_faiss.py --images-dir data/processed/crops --tag crops   # compare crops vs originals
python scripts/03_clip_faiss.py --query my_photo.jpg                            # search one image
python scripts/04_paddleocr.py --images-dir path/to/label_photos                # OCR your own photos
python scripts/08_no_match.py --list-classes                                    # exact class names for the hidden sets
python src/no_match.py                                                          # print the current threshold and test it
python demo.py photo.jpg --ocr --catalogue data/catalogue/catalogue_template.csv  # + read the label
python demo.py photo.jpg --no-adapter                                           # Progress 4 version (v1)
python demo.py photo.jpg --detect                                               # YOLOv8 crop first (needs best.pt)
python scripts/14_real_photos.py --folder path/to/our_photos                    # test on YOUR phone photos
```
For `--folder`, put photos in `path/to/our_photos/<CLASS NAME>/` (a name from the 50 classes,
e.g. `BATTERY`) and photos of parts the shop does not stock in `path/to/our_photos/_unknown/`.
For `--ocr`, a `category` column in the catalogue (the class name of each part number) lets the
decision check that the photo and the label agree. The demo uses `data/catalogue/catalogue.csv`
if it exists (put the real catalogue there), else the made-up `demo_catalogue.csv`.
For `--detect`, put Member 4's Colab `best.pt` at `outputs/yolo/carparts_seg/weights/best.pt`
(the copy there now is an interrupted 1-epoch CPU run, only good for checking that the code runs).

## Results

See **[docs/RESULTS.md](docs/RESULTS.md)**: senior vs ours on the same photos, bad photos, real
street photos, what we changed compared with the senior project, and the limits.

## Tests

```bash
pytest                        # from the project root
python tests/test_utils.py    # same checks, no pytest needed
python tests/test_fusion.py
python tests/test_eval.py
```
38 tests: the part-number normaliser and regex, the `is_no_match` rule, the hybrid decision order
(exact part number beats a look-alike photo; a close number needs the photo to agree), OCR
look-alike folding, photo tips, the Recall / FAR / threshold helpers, the adapter (starts as plain
CLIP) and the senior score formula. No dataset needed.

## Things to know (good material for your report)

- **Domain mismatch:** the YOLO set is *body* parts (bumper, door, light); the Kaggle set is
  *mechanical* parts (ignition coil, leaf spring). Expect many "fallback" (no detection) cases
  in step 02. Record the percentage.
- **Class-level, not part-number-level:** Recall checks the part *type*. Your real
  goal (part numbers) needs your own catalogue and photos.
- **OCR needs resolution:** Kaggle images are 224x224, so OCR will mostly fail on them.
  Test on real label photos too. The hybrid rule is unit-tested but not yet measured on real
  label photos: that needs photos of labels with known part numbers.
- **Catalogue template rows are made up** (`EX-...` numbers). Replace them with real data.
- **Two thresholds in `config.yaml`, one per score:** `no_match_threshold` (0.92) is for plain CLIP
  (v1); `adapter_threshold` (0.83) is for CLIP + adapter (v2). Never mix them. The ViT-L/14 ones
  are in `outputs/compare/thresholds.json`. Re-tune after any change to the model or gallery.
- **When the gallery changes a lot (new shop photos), retrain the adapter** (seconds) and
  re-tune the threshold.
- **Match models to the existing project:** the senior project uses ViT-L/14. Change
  `CLIP_MODEL` / `CLIP_PRETRAINED` in `src/config.py`, or use `--tag vitl14` as shown above.
- Models download on first run (CLIP ~350 MB, ViT-L/14 ~900 MB, BGE-M3 ~2 GB, PaddleOCR a few
  hundred MB). For a live demo set `HF_HUB_OFFLINE=1` after the first download.
