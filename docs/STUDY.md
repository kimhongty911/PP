# The study, step by step

Project: **Data Analysis and Machine Learning for Car Part Retrieval**

For the person who wants to run the study again.

Every number in the results comes from one of these scripts in `code/scripts/`. The order of this table works.
Put the Kaggle set [“50 types of car parts”](https://www.kaggle.com/datasets/gpiosenka/car-parts-40-classes) into
`data/raw/kaggle_50_car_parts/` first (folders `train`, `valid`, `test`).

## The steps

| Steps | What they do | Main result |
|---|---|---|
| 00, `count_photos.py`, 06, 07 | Get the photos, count them, find broken photos, copies and near-copies | `outputs/photo_check/`, `outputs/photo_overview/` |
| 01, 18 | YOLOv8 on photos of whole cars: train, whole photo against crop | `outputs/part_crop/` |
| 03, 09, 10 | CLIP vectors, list of clean test photos | `data/clean_test_ids.csv` |
| 08, 11, 12 | “No match” test, train the adapter, compare all versions | `outputs/senior_vs_ours/summary.csv` |
| 13, 14 | Bad photos, street photos | `outputs/bad_photos/`, `outputs/real_photos/` |
| 15, 21 | Read labels: simulated labels, 1,892 catalogue photos | `outputs/photo_label/`, `outputs/real_label/` |
| 16, 17 | Typed search with a made-up catalogue | `outputs/typed_search/` |
| 19, 20 | Real catalogue and real searches (Amazon.com), typed search on them | `outputs/real_typed_search/` |
| 23, 24 | Photos that real customers took of labels: get them, test them | `outputs/label_photos/` |
| 29 | **The complete photo workflow**: YOLOv8 crop, both branches, order of the parts | `outputs/photo_workflow/` |
| 30 | How sure are the numbers: ranges, tests of the differences, the most common mistakes | `outputs/statistics/` |
| 31 | Is CLIP a good choice: five image models on our photos | `outputs/model_check/` |
| 25 | Speed with the real models and with 100,000 parts | `outputs/speed/` |
| 26, 27, 28 | Result of the user test, table of requirements and tests, numbers for the charts of the web demo | `docs/`, `webapp/frontend/` |

For the best model add `--tag vitl14` (steps 10 to 14), as written at the top of each script. Step 01 needs a graphics
card (about 25 minutes); everything else runs on a normal processor. Steps 19 and 23 download several GB once, step 31 downloads 0.8 GB.

## Good to know

- **Four limits, never mix them.** `code/config.yaml` holds one limit for each kind of score: plain CLIP, CLIP with adapter,
  words on the made-up catalogue, words on the real catalogue. The ones for the big CLIP model are in
  `outputs/senior_vs_ours/thresholds.json`. Measure them again after a change of model or gallery.
- **The YOLO weights** are looked for in `outputs/part_detector/carparts_seg_50ep/`, then in `carparts_seg_50ep_rerun/`.
- **PaddleOCR**: the system runs its newest label models (PP-OCRv6) with ONNX Runtime, because that is 20 times faster on a
  normal processor. The `paddleocr` package itself is only needed for steps 15 and 21.
- Steps 02, 04, 05 and 22 were first tries. Steps 18, 20, 21, 24 and 29 replaced them, so they were removed.
- **Photos and listings from Amazon** are used for tests only and are not shared ([REAL_DATA.md](REAL_DATA.md)).

## One search in the terminal

Type these commands in the folder `code/`, with the Python of the project:

```bash
python find_car_part.py ../demo/photos/1_battery.jpg
python find_car_part.py --text "front brake pads"
```

## All tests

```bash
python -m pytest -n 3 -m "not browser and not models"   # logic, pages, database, security: about 1 minute
python -m pytest -n 2 -m browser                        # real Chrome: phone sizes, keyboard, accessibility
python -m pytest -m models                              # the real AI models, without internet
cd webapp && npm test                                   # the website
cd webapp && python pipeline.py                         # all checks and a build
```
