# Data Analysis and Machine Learning for Car Part Retrieval

**Car Part Finder**, the web app of this project. Group 7, Project Practicum, Royal University of Phnom Penh.

Take a photo of a car part, or type its number or name. The system answers with the **exact part number** when it can
read it, with the **part type** when it can only see the part, and with **“No match”** when it is not sure. It runs on
one computer in the shop, without internet and without a graphics card.

<img src="docs/images/home_phone.png" width="240" alt="First page on a phone"> <img src="docs/images/result_label.png" width="240" alt="Exact part number">

## Start the web app

```bash
cd webapp
npm start
```

<img src="docs/images/webapp_test.png" width="620" alt="The page Test: every answer of the AI is checked">

The browser opens http://localhost:3000 with four pages: **Demo** (your own photo, words, or eight ready demos), **Test** (the AI
answers test photos and every answer is checked), **Results** and **How it works**. Before a presentation, `npm run check` says if
everything is ready. All commands: [webapp/README.md](webapp/README.md). New computer: [docs/OPERATIONS.md](docs/OPERATIONS.md), section 1.

One search in the terminal, without the web app:

```bash
..\.venv\Scripts\activate          # on our laptop: use the Python of the project
cd code
python find_car_part.py ../demo/photos/1_battery.jpg
python find_car_part.py --text "front brake pads"
```

## Folders

```
car-part-retrieval/
├── README.md        start here
├── code/            the AI code and the study
│   ├── car_part_retrieval/    one file per step: YOLOv8, CLIP, PaddleOCR, BGE-M3, FAISS, combine and rank
│   ├── scripts/               the study, one step per file (00 to 31)
│   ├── find_car_part.py       one search in the terminal
│   └── config.yaml            the limits for “Probably” and “No match”
├── data/            the datasets: catalogue/ (parts, names, searches), raw/ (downloads, not in git)
├── outputs/         trained models and the results of each step (not in git)
├── webapp/          the web app
│   ├── frontend/              the pages (Node.js)
│   ├── backend/               AI search, database, staff pages (Python)
│   └── pipeline.py            tests, build and release
├── demo/            photos for the demo, and saved results
├── tests/           automatic tests
├── docs/            requirements, architecture, results, user guide
├── report/          the final report, the two requirement documents, and the guidelines of the university
└── slides/          the final presentation, and the slides of each progress report
```

Commands of the study are typed in `code/`, commands of the web app in `webapp/`, tests in the project folder.

## Results in short

| Test | Before | Now |
|---|---|---|
| Right part type first (Recall@1), 185 clean test photos | 0.849 | **0.978** |
| Wrong answers on parts the shop has | 14.2% | **0%** |
| Parts the shop does not have that still get an answer (FAR) | 100% | **12.4%** |
| 994 phone photos of real customers: right / wrong answers | 39% / 61% | 34% / **7%** (the rest: “No match”) |
| Exact part number found when a person can read it on the photo (43 photos) | 5% | **73%**, none wrong |

“Before” is the pipeline we started from: the same CLIP model, no adapter, no “No match”. Rows 1 to 3 count only the sure
answers. With the “Probably” answers, made for phone photos, the clean photos get 93% right, 2.5% wrong and 31% FAR.
Everything we measured, also what did not work: [docs/RESULTS.md](docs/RESULTS.md).

## How it works

```mermaid
flowchart TD
  photo([1. The customer sends a photo]) --> yolo[2. YOLOv8 finds and crops the part]
  yolo --> clip[CLIP + our adapter:<br/>photo → vector]
  yolo --> ocr[PaddleOCR reads<br/>the text on the label]
  subgraph image[Image branch]
    clip --> faiss1[FAISS: the most<br/>similar photos]
  end
  subgraph text[Text branch]
    ocr --> bge[Part numbers, and BGE-M3:<br/>words → vector]
    bge --> faiss2[FAISS: the catalogue text<br/>with the same meaning]
  end
  faiss1 --> combine[3. Combine and rank the candidates]
  faiss2 --> combine
  combine --> answer([4. Part number, part type, or “No match”])
```

- **Step 1 is careful.** YOLOv8 knows lights, mirrors and wheels. Its crop is searched only when CLIP agrees with it; otherwise
  the whole photo is searched, or the box that the customer drew.
- **A part number that was read decides.** Then the look, then look and words together. The parts whose photo and text are
  most like the customer's photo come first.
- **“Probably” or “No match” when unsure.** The limits are measured on photos, not guessed.
- **Typed words** are compared with part numbers, then with part names, then by meaning (BGE-M3 and FAISS).

Diagrams of every step and every error case: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Documents

| For | Document |
|---|---|
| Customers and staff | [USER_GUIDE](docs/USER_GUIDE.md) |
| The person who runs the system | [OPERATIONS](docs/OPERATIONS.md) |
| What it must do, and how well | [REQUIREMENTS](docs/REQUIREMENTS.md), [NONFUNCTIONAL_REQUIREMENTS](docs/NONFUNCTIONAL_REQUIREMENTS.md) |
| Which test checks which requirement | [TRACEABILITY](docs/TRACEABILITY.md) |
| How it is built | [ARCHITECTURE](docs/ARCHITECTURE.md), [DATABASE](docs/DATABASE.md) |
| Final report and presentation | [report/](report/), [slides/](slides/) |
| Data and results | [REAL_DATA](docs/REAL_DATA.md), [SHOP_CATALOGUE](docs/SHOP_CATALOGUE.md), [RESULTS](docs/RESULTS.md) |
| Test with users | [USABILITY_TEST](docs/USABILITY_TEST.md) |
| Team and changes | [TEAM](docs/TEAM.md), [CHANGELOG](docs/CHANGELOG.md) |

## Tests

```bash
python -m pytest -n 3 -m "not browser and not models"   # logic, pages, database, security: about 1 minute
python -m pytest -n 2 -m browser                        # real Chrome: phone sizes, keyboard, accessibility
python -m pytest -m models                              # the real AI models, without internet
cd webapp && npm test                                   # the website, 1 second
cd webapp && python pipeline.py                         # all checks and a build
```

## The study, step by step

Every number in the results comes from one of these scripts in `code/scripts/`. The order of this table works.
Put the Kaggle set [“50 types of car parts”](https://www.kaggle.com/datasets/gpiosenka/car-parts-40-classes) into
`data/raw/kaggle_50_car_parts/` first (folders `train`, `valid`, `test`).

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
| 26, 27, 28 | Result of the user test, table of requirements and tests, numbers for the charts of the web app | `docs/`, `webapp/frontend/` |

For the best model add `--tag vitl14` (steps 10 to 14), as written at the top of each script. Step 01 needs a graphics
card (about 25 minutes); everything else runs on a normal processor. Steps 19 and 23 download several GB once, step 31 downloads 0.8 GB.

Good to know:
- **Four limits, never mix them.** `code/config.yaml` holds one limit for each kind of score: plain CLIP, CLIP with adapter,
  words on the made-up catalogue, words on the real catalogue. The ones for the big CLIP model are in
  `outputs/senior_vs_ours/thresholds.json`. Measure them again after a change of model or gallery.
- **The YOLO weights** are looked for in `outputs/part_detector/carparts_seg_50ep/`, then in `carparts_seg_50ep_rerun/`.
- **PaddleOCR**: the app runs its newest label models (PP-OCRv6) with ONNX Runtime, because that is 20 times faster on a
  normal processor. The `paddleocr` package itself is only needed for steps 15 and 21.
- Steps 02, 04, 05 and 22 were first tries. Steps 18, 20, 21, 24 and 29 replaced them, so they were removed.
- **Photos and listings from Amazon** are used for tests only and are not shared ([docs/REAL_DATA.md](docs/REAL_DATA.md)).
