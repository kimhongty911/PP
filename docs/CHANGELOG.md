# Changes

What changed against the plan or the last version, why, and what it touches. “Approved” is empty until a person signs.

## Changes of the plan (scope)

| No. | Date | Change | Why | Requirements | Approved (name, date) |
|---|---|---|---|---|---|
| C1 | 15.12.2026 | No Khmer search | The catalogue has no Khmer names, and we have no real Khmer searches to test with | FR-06 | |
| C2 | 15.12.2026 | Part number first, instead of one mixed score | A number that was read correctly must not lose against a photo that only looks alike | FR-03 | |
| C3 | 15.12.2026 | Real public data (Amazon.com) next to the made-up catalogue | Tests with made-up data look too good | FR-04, FR-06, FR-10 | |
| C4 | 22.12.2026 | Label photos from the internet instead of a partner shop | We found no shop in Phnom Penh that takes part. Photos that customers took of their parts replace it | FR-03, NFR-02 | |
| C5 | 22.12.2026 | A web app with a database, instead of a command line program | Customers and staff cannot use a command line | FR-01 to FR-22 | |
| C6 | 22.12.2026 | A second answer level, “Probably”, for phone photos | With one strict limit 84% of the photos of real customers got no answer | FR-01, FR-07, FR-16, NFR-02 | |
| C7 | 23.12.2026 | New project title: “Data Analysis and Machine Learning for Car Part Retrieval” | The project is a data analysis project, and the title now says so. Only the title changes: the web app is still called Car Part Finder | none | |
| C8 | 23.12.2026 | Every photo goes through one workflow: YOLOv8 → image branch and text branch → combine and rank → answer | The app used YOLOv8 only on request and BGE-M3 only for typed words. The plan of the project says both belong to every photo | FR-01, FR-02, FR-03, FR-07, FR-08 | |
| C9 | 23.12.2026 | One web app that starts with one command and has a page to test the AI live | Two programs and files to double click were hard to use and to explain | none | |

## Study, report and slides (23.12.2026, no change of the web app)

- **Step 30**, how sure are the numbers: 95% ranges, tests of the differences between the systems, the same “No match” rule for all systems, and
  the most common mistakes ([RESULTS.md](RESULTS.md), section 12).
- **Step 31**, is CLIP a good choice: five image models on the same photos, each with our adapter. The models of the project do not change.
- **Pipeline**: the finished code ran 20 times in a row, 20 runs passed ([evidence/pipeline_runs.csv](evidence/pipeline_runs.csv)). Version 1.2.0 is on DEV and UAT.
- The two requirement documents now also exist in the form of the university ([report/](../report/)).
- [RESULTS.md](RESULTS.md) says “baseline” everywhere for the pipeline that we compare with.
- Final report: format of the template, more literature, methods and statistics. New: slides for the final presentation ([slides/](../slides/)).

## Documents (29.12.2026, no change of the system)

- New slides for the mid-term presentation: [Mid-Term PP](<../slides/Mid-Term PP.pdf>), 19 slides. They replace the slides of 25.12.2026.
- Report, slides and README now use the same numbers and words. Example: wrong answers on customer photos go from 60.8% (baseline, the
  “old system” of the slides) to 7.4%.
- Report: the number of returned car parts (19.4%) now comes from the National Retail Federation itself, not from a magazine.

## Documents (25.12.2026, no change of the system)

- New [README](../README.md) with pictures. The steps of the study moved to [STUDY.md](STUDY.md).
- The final report and the final slides are now on GitHub, in [report/](../report/) and [slides/](../slides/).

## Version 1.2.0 (23.12.2026)

- **One web app, one command**: `npm start` in the folder `webapp/`. The website (`webapp/frontend/`, Node.js) and the AI
  search with database and staff pages (`webapp/backend/`, Python) are now together. The files to double click are gone.
- **New page “Test”**: asks the AI any number of the 185 test photos, or the eight demos, checks every answer and counts.
  A click on an answer shows the reasons for it.
- The website has four clear pages: Demo, Test, Results, How it works.
- `npm run check` asks the real AI the demos and some test photos in the terminal, for the minutes before a presentation.
- `npm run staff -- name` makes an account for the staff pages.
- **New folders**: `code/`, `data/`, `outputs/`, `webapp/`, `demo/`, `tests/`, `docs/`, `report/`, `slides/`.
- Fixed: the speed test of the photo search alone (`25_speed_test.py --gallery`) used a function that did not exist any more.

## Version 1.1.0 (23.12.2026)

**New**
- YOLOv8 looks at every photo and cuts out the light, mirror or wheel that it finds. The crop is searched only when CLIP
  agrees with it. The answer page shows the box. The option “The photo shows a whole car” is not needed any more.
- The words on the label go through BGE-M3 and FAISS. When the look alone is not enough but the words mean the same kind
  of part, the answer is “Probably” instead of “No match”.
- The parts of the found type are in a useful order: the ones whose photo and text are most like the customer's photo
  come first, not the most popular ones.
- FAISS now searches in both branches (`code/car_part_retrieval/vector_search.py`), and the vectors of the catalogue photos are
  in the database.
- `find_car_part.py` shows the same four steps on the command line, and its picture shows the box and the crop of YOLOv8.
- `pipeline.py --one-by-one` runs the checks one after the other, for a computer with little free memory.
- Test of the complete workflow (step 29, [RESULTS.md](RESULTS.md), section 11). On photos with a label the customer's own part is on
  the answer page in 44% of the searches instead of 29%. The price: answers for parts that the shop does not have go
  from 13.9% to 14.8%, and 95% of the photo searches now take at most 1.55 s instead of 0.93 s (goal: 10 s).

**Removed**
- First tries that later steps replaced: study steps 02, 04, 05 and 22 with their results, the YOLOv8 test run with one epoch, the
  run that stopped at epoch 10, and the practice files for cleaning a CSV.
- Code that nothing used any more, and caches.

## Version 1.0.0 (22.12.2026)

**New**
- Web app: search by photo, label, number and name; catalogue; answers with a reason; feedback.
- Staff pages: parts, CSV files, shop photos without training, doubtful answers, dashboard, accounts, record of changes.
- Database (SQLite) with numbered upgrades, daily checked backups and a tested way back.
- Three separate systems (DEV, UAT, PROD) and one command for checks, build, release and way back (`pipeline.py`).
- Alerts, health pages and numbers for monitoring.
- Search by part name in English and French (`data/catalogue/part_type_names.csv`): right answers on real customer
  searches went from 52% to 54% ([RESULTS.md](RESULTS.md), section 10).
- Test with label photos of real customers (step 24, [RESULTS.md](RESULTS.md), section 9).
- Demo website in Node.js for the presentation, with charts of the study ([README](../webapp/README.md), 23.12.2026).
  The JSON API now also gives the limit of each answer.

**Changed**
- Label reader: PP-OCRv6 “small” with ONNX Runtime instead of PP-OCRv6 “medium” with PaddleOCR. One photo takes about
  0.7 s instead of 15 to 17 s, and the program no longer crashes on Windows. Lines that are hard to read are read a second
  time, upside down. On the label photos the new reader finds more right numbers ([RESULTS.md](RESULTS.md), section 9).
- Two limits for photos instead of one. The old limit comes from clean studio photos, and 84% of the phone photos of real
  customers got “No match”. Between the new lower limit and the old one the answer is now “Probably, please compare”:
  33% of these photos get the right number or type instead of 15%. The price: wrong answers go from 1% to 7%, and answers for parts that
  the shop does not have go from 2% to 14%.
- Photos that the shop adds decide only from the strict limit on. Phone photos look alike because of hands, floors and
  boxes.
- Search for almost equal numbers: about 13 times faster with 1,892 parts, and fast enough for 100,000 parts. The answers
  are the same (compared on 360 real cases, and in `tests/test_hybrid_decision.py`).

**Fixed (found while testing the real system)**
- Every start gave a false “too many errors” alert, because the health page answers “not ready” while the models load.
  Health pages do not count any more.
- Text that the label reader could hardly read was shown to customers as if it was on their label. Now it is not used, not
  shown and not saved.
- Setup crashed on a computer without the Amazon catalogue. It now says what to do, and it works with only your own file.
- When two checks of the pipeline ended at the same moment, both could write the first line of its record, and the share of
  good runs was then wrong (23.12.2026). Now they write one after the other.
- Closing the window of `start_web_app.bat` did not stop the web app: it went on without a window and kept its memory
  (23.12.2026). Now closing the window and Ctrl+C both stop it.

## Before version 1.0.0

Study steps 00 to 22 on the command line: see the git history and [RESULTS.md](RESULTS.md).
