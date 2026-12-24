# Results: the baseline and our system

All numbers come from the scripts in `code/scripts/` (steps 11-31) and the CSV files they write to
`outputs/`. Re-run the scripts to reproduce them. Sections 4 and 5 are SIMULATED; sections 7 and 8
repeat them on REAL public data from Amazon.com ([REAL_DATA.md](REAL_DATA.md)). Section 9 is the test
closest to a real shop: phone photos that real customers took. Section 11 tests the complete workflow of the app on them.
Section 12 says how sure the numbers are, and compares CLIP with other image models.

Names used below:
- **baseline**: the existing pipeline that we compare with ([code/car_part_retrieval/senior_rules.py](../code/car_part_retrieval/senior_rules.py)): its
  photo preprocessing, its score `0.75 / (1 + squared L2)` and its fixed 0.35 "no match" line
  (results are still shown below it). "As built" = with its CLIP model, ViT-L/14. Its rules are not our work: they were
  copied as exactly as possible from an earlier student project (the source is named in that file), so that they could be
  measured on our data.
- **v1**: ours at Progress 4, plain CLIP + a threshold tuned on validation data.
- **v2**: ours now, CLIP + a small adapter ([code/car_part_retrieval/clip_adapter.py](../code/car_part_retrieval/clip_adapter.py)), threshold tuned on
  validation data.
- **Right / wrong**: share of photos of parts the shop HAS that get the right / a wrong answer.
  The rest get "No Match, please retake the photo".
- **FAR**: share of photos of parts the shop does NOT have that still get an answer (always a
  wrong part). CRR = 1 - FAR. Target: FAR <= 10% on the tuning data.

## 1. Kaggle clean test

185 test photos with no near-copy in train. No Match = 10 folds, every class is "not in stock"
once (step 12, `outputs/senior_vs_ours/summary.csv`).

| System | CLIP | R@1 | R@5 | Right | Wrong | FAR | CRR |
|---|---|---|---|---|---|---|---|
| baseline (as built) | ViT-L/14 | 0.849 | 0.957 | 85.8% | 14.2% | 100% | 0% |
| baseline | ViT-B/32 | 0.708 | 0.914 | 72.0% | 28.0% | 100% | 0% |
| v1 (Progress 4) | ViT-B/32 | 0.838 | 0.946 | 36.8% | 3.5% | 12.4% | 87.6% |
| **v2** | ViT-B/32 | **0.919** | 0.935 | 64.1% | 0.3% | 11.4% | 88.6% |
| v1 | ViT-L/14 | 0.919 | 0.984 | 48.8% | 2.4% | 11.4% | 88.6% |
| **v2** | ViT-L/14 | **0.978** | 0.984 | 71.8% | 0.0% | 12.4% | 87.6% |

- Over 3 training seeds the adapter gives R@1 0.926 (sd 0.007) on ViT-B/32 and 0.973 (sd 0.004)
  on ViT-L/14 (step 11, `outputs/clip_adapter/<tag>/test_results.csv`).
- On ViT-B/32 the adapter lowers R@5 a little (0.946 -> 0.935) while R@1 goes up 8 points.
- Even if the baseline's 0.6 "low confidence" message counted as No Match, its ViT-B/32 rules
  would still give a wrong part for 38.9% of not-in-stock parts; with ViT-L/14 the FAR is 9.2%,
  but then only 29.8% of in-stock photos get the right answer.
- When YOLO finds nothing, the baseline searches with a 70% centre crop: R@1 drops to
  0.405 (ViT-B/32) and 0.632 (ViT-L/14).

## 2. Bad photos

The same 185 photos made dark, overexposed, low contrast, blurry, noisy, low resolution, heavy
JPEG, angled, partly hidden, cluttered, or a mix of these. Average of the 11 conditions
(step 13, `outputs/bad_photos/`; charts `recall_by_condition*.png`, `wrong_by_condition*.png`).

| System | CLIP | R@1 | R@5 | Right | Wrong | No Match |
|---|---|---|---|---|---|---|
| baseline (as built) | ViT-L/14 | 0.660 | 0.842 | 66.0% | 34.0% | 0% |
| **v2** | ViT-L/14 | **0.851** | 0.883 | 37.1% | 0.7% | 62.2% |
| baseline | ViT-B/32 | 0.456 | 0.714 | 45.6% | 54.4% | 0% |
| v1 | ViT-B/32 | 0.534 | 0.772 | 1.8% | 0.7% | 97.5% |
| **v2** | ViT-B/32 | **0.727** | 0.777 | 25.1% | 1.0% | 73.9% |

- Our system is better at rank 1 in every one of the 12 conditions, on both models.
- The baseline never says No Match, so every miss becomes a wrong answer: one in three
  bad photos (as built, ViT-L/14). Ours asks for a better photo instead, so "Right" is lower but
  wrong answers stay at about 1%.
- The worst condition for everyone is "cluttered" (the part on top of another part's photo).
  R@1: baseline as built 0.31, ours on ViT-L/14 0.59. Ours still gives a wrong part for 5% of those
  photos (8% on ViT-B/32), against 69% for the baseline.

## 3. Real street photos

carparts-seg TEST photos of real cars: 287 parts the shop has, in 4 of our 50 classes
(headlights, taillights, rims, side mirrors), and 874 parts it does not have (bumpers, doors,
glass, hood, trunk). Thresholds re-tuned on the carparts-seg VAL photos (step 14,
`outputs/real_photos/summary.csv`).

| Gallery | System | R@1 | R@5 | Right | Wrong | FAR |
|---|---|---|---|---|---|---|
| A: catalogue photos only | baseline | 0.153 | 0.348 | 15.3% | 84.7% | 100% |
| A | v1 | 0.328 | 0.613 | 14.3% | 7.7% | 8.4% |
| A | v2 | 0.526 | 0.585 | 21.6% | 0.3% | 11.1% |
| B: + 3,002 real shop photos | baseline | 0.882 | 0.986 | 88.2% | 11.8% | 100% |
| B | v1 | 0.948 | 0.983 | 64.5% | 3.1% | 6.8% |
| B | v2 (adapter not retrained) | 0.937 | 0.983 | 42.5% | 0.3% | 11.7% |
| B | **v2 retrained with the shop photos** | **0.965** | 0.976 | **78.4%** | **0.0%** | 13.3% |

- Catalogue-style photos alone do not work well for real photos (gallery A). Adding the shop's
  own real photos to the gallery is the biggest single gain (gallery B).
- Retraining the adapter on catalogue + shop photos takes seconds and is the best real-photo
  system. It also stays good on the Kaggle clean test (R@1 0.941).
- The FAR on the real test photos (13.3%) is a bit above the 10% target set on the VAL photos.
- Side mirror has only 1 test photo after the size filter, so its result means nothing.

The same test on ViT-L/14, the CLIP size of the baseline (step 14 `--tag vitl14`,
`outputs/real_photos/summary_vitl14.csv`):

| Gallery | System | R@1 | R@5 | Right | Wrong | FAR |
|---|---|---|---|---|---|---|
| A: catalogue photos only | baseline (as built) | 0.307 | 0.627 | 30.7% | 69.3% | 100% |
| A | v1 | 0.443 | 0.631 | 35.2% | 8.4% | 7.1% |
| A | v2 | **0.638** | 0.683 | 46.0% | 4.5% | 8.4% |
| B: + 3,002 real shop photos | baseline (as built) | 0.899 | 0.976 | 89.9% | 10.1% | 100% |
| B | v1 | 0.955 | 0.993 | 71.4% | 3.1% | 6.3% |
| B | v2 (adapter not retrained) | 0.927 | 0.983 | 73.2% | 3.5% | 9.6% |
| B | **v2 retrained with the shop photos** | 0.944 | 0.962 | **75.6%** | **0.0%** | 12.5% |

- Against the baseline as built, ours is better in both galleries: R@1 0.307 -> 0.638 with
  catalogue photos only, and 0.899 -> 0.944 with shop photos, with 0% wrong answers instead of 10.1%.
- With shop photos in the gallery, plain CLIP (v1) has the highest R@1 here (0.955), but 3.1% wrong
  answers. The retrained adapter gives no wrong answers.
- On real photos the big model is not better than the small one: the best system reaches R@1 0.944
  on ViT-L/14 and 0.965 on ViT-B/32. The shop's own photos matter more than the model size.

## 4. Photo + label (SIMULATED)

This test is simulated; section 8 repeats it on real product photos (step 15, `outputs/photo_label/`):
MADE-UP part numbers (`data/catalogue/made_up_part_numbers.csv`, 4 per class, brand DEMOBRAND) are
printed on labels and pasted onto the 185 clean test photos by code. Same 10 folds and
thresholds as the No Match test (ViT-B/32 + adapter v2). In-stock rows pool 1,665 photo checks
(185 x 9 folds); FAR uses 185 photos of hidden parts. Bad photo = darker, blurred, noisy, JPEG q30.

| Photo | System | Exact number | Right type, no number | Wrong | No Match | FAR |
|---|---|---|---|---|---|---|
| Clear label | image only | 0% | 18.4% | 0.2% | 81.4% | 2.7% |
| Clear label | **hybrid (ours)** | **91.9%** | 1.1% | **0%** | 7.0% | 2.7% |
| Small tilted label | image only | 0% | 36.6% | 0.1% | 63.2% | 4.9% |
| Small tilted label | **hybrid (ours)** | **96.5%** | 1.1% | **0%** | 2.3% | 4.9% |
| Clear label, bad photo | image only | 0% | 8.4% | 0.3% | 91.3% | 1.1% |
| Clear label, bad photo | **hybrid (ours)** | **100%** | 0% | **0%** | 0% | 1.1% |
| Small tilted label, bad photo | image only | 0% | 17.2% | 0.5% | 82.2% | 4.9% |
| Small tilted label, bad photo | **hybrid (ours)** | **100%** | 0% | **0%** | 0% | 4.9% |
| No label | both (same) | 0% | 58.7% | 0.1% | 41.2% | 10.8% |

Reading the right number from the label (all 185 photos):

| Label | Fixed pattern (baseline) | Ours (catalogue matching) |
|---|---|---|
| Clear | 0% | 92% (170) |
| Small, tilted | 0% | 97% (179) |
| Clear, bad photo | 0% | 100% (185) |
| Small, tilted, bad photo | 0% | 100% (185) |

- Only the label can give the exact number; with a readable label the hybrid gives it for
  92-100% of photos, with 0 wrong answers.
- The label route adds no false answers: FAR is the same for image only and hybrid in every row
  (numbers of parts not in stock are not in the catalogue).
- A big label hides part of the part, so image only says No Match more often (41% -> 63-91%).
  Safe, not wrong.
- The fixed pattern of the baseline reads 0 because it knows only 3 shapes (like AB1234, AB12-34, 12345AB).
  Toyota-, Bosch-, NGK- and Honda-style numbers fit none of them; only 4 of our 200 made-up
  numbers do. A limit of its shapes, not of OCR.
- 12 of the 15 clear-label misses are the number read in pieces (10 are Bosch-style numbers
  printed with spaces). Next step: join nearby OCR pieces before matching. We did not change the
  rule after seeing these results. Why bad-photo labels read better (100%) was not checked.

## 5. Typed text search (SIMULATED queries)

What a customer or the shop staff types, in English or French, or a part number
(step 17, `outputs/typed_search/summary.csv`; `python find_car_part.py --text "..."` in `code/`). The catalogue is the
SYNTHETIC one (200 parts, step 16). The 200 word queries were written by us
(`data/catalogue/typed_queries.csv`): for each part type an English name, an English
description, a French name and a French description, worded differently from the catalogue.
The 400 number queries are the 200 catalogue numbers as printed and with one slip. No Match:
the same 10 folds as the photo test (5 part types removed each time). BGE-M3's own line t_text
was chosen on queries about 25 part types (lowest t with FAR <= 10%) and is reported on the
other 25: 0.585. Word queries count as right with the right part type; number queries only
with the exact part.

| Queries (test half) | System | Right | Wrong | No answer | FAR |
|---|---|---|---|---|---|
| Words, English + French (900 checks, 100 hidden) | BGE-M3 alone (always answers) | 64.3% | 35.7% | 0% | 100% |
| Words, English + French | **ours: BGE-M3 + its own line** | 36.2% | **1.8%** | 62.0% | **9.0%** |
| Part numbers (1,800 checks, 200 hidden) | BGE-M3 alone | 59.3% | 40.7% | 0% | 100% |
| Part numbers | **ours: exact, then one slip away** | **92.5%** | **0%** | 7.5% | **0%** |

By query type (ours; BGE-M3 alone in brackets):

| Queries | Right | Wrong | FAR |
|---|---|---|---|
| English name ("brake disc") | 72.4% (88.4%) | 3.6% (11.6%) | 24% (100%) |
| English description | 24.4% (46.7%) | 3.6% (53.3%) | 4% (100%) |
| French name ("disque de frein") | 24.0% (57.3%) | 0% (42.7%) | 4% (100%) |
| French description | 24.0% (64.9%) | 0% (35.1%) | 4% (100%) |
| Part number as printed | 100% (64.9%) | 0% (35.1%) | 0% (100%) |
| Part number with one slip | 85.0% (53.7%) | 0% (46.3%) | 0% (100%) |

- Part numbers first is right: with the number, 92.5% right and 0 wrong. BGE-M3 on numbers
  gives a wrong part 41% of the time.
- BGE-M3 understands words in both languages (64% right type when forced to answer), but it
  always answers, also for parts the shop does not have (FAR 100%). Its own line cuts wrong
  answers from 36% to 2% and FAR to 9%, but then it answers only 38% of word queries.
- Its score separates "in stock" from "not in stock" poorly (AUROC 0.69). Mistakes are
  look-alike names: "ignition plug" -> IGNITION COIL, "rear light" -> HEADLIGHTS, "engine
  radiator" -> RADIATOR FAN when the right part type is not in stock.
- One line for all word queries is not equal for all: English names reach FAR 24% (above
  target), French queries are answered less often (24%) but never wrongly.
- Progress 4 (100-part catalogue, 40 queries) found BGE-M3 90% right on English and
  French descriptions. Our queries are reworded on purpose (synonyms, functions), which is harder.

## 6. YOLO crop (steps 01 and 18)

**Training.** YOLOv8n-seg was trained on the Ultralytics carparts-seg set on Google Colab
(T4 GPU): 50 epochs, image size 640, batch 16, seed 0. To see if the training can be repeated,
the same recipe was run again on our own GPU (RTX 4060 laptop GPU, step 01 with
`--name carparts_seg_50ep_rerun --workers 4`, 24 min); the project uses these weights. The best
epoch's weights are scored on the val and test splits, like in the first run
(`outputs/part_detector/carparts_seg_50ep_rerun/final_metrics.csv`).

| Run | Best epoch | Val box mAP50 | Val mask mAP50-95 | Test box mAP50 | Test mask mAP50-95 |
|---|---|---|---|---|---|
| First run, Google Colab (numbers from its notebook) | 36 | 0.671 | 0.539 | 0.718 | 0.571 |
| **Second run, own computer** | 42 | 0.661 | 0.533 | 0.720 | 0.570 |

- The second run lands within 0.01 of the first one on every score, so the recipe is
  reproducible.

**Crop test A: the 185 clean Kaggle test photos** (step 18, `outputs/part_crop/original/summary.csv`;
CLIP ViT-B/32 + adapter v2, all 50 types in stock, t = 0.83, the simple crop rule: the most
confident box with confidence 0.5 or more, squared with a 10% margin; no box -> the whole photo).

| Search with | Photos | R@1 | R@5 | Right | Wrong | No Match |
|---|---|---|---|---|---|---|
| Whole photo | 185 | **0.919** | 0.935 | 62.2% | **0.5%** | 37.3% |
| YOLO crop (no box -> whole photo) | 185 | 0.838 | 0.849 | 53.5% | 1.6% | 44.9% |
| Whole photo, only the 51 photos with a box | 51 | **0.922** | 0.961 | 70.6% | **0%** | 29.4% |
| YOLO crop, the same 51 photos | 51 | 0.627 | 0.647 | 39.2% | 3.9% | 56.9% |

- YOLO found a box on 51 of 185 photos (27.6%); the median box covers 49% of the photo.
- The boxes have body-part names: back glass 14, front glass 12, front light 6, front bumper 6,
  back light 5, hood 5, others 3. YOLO knows only the 23 body-part classes of carparts-seg, so on
  engine parts (fuel injectors, instrument clusters, fuse boxes...) it fires on the wrong thing.
- On Kaggle photos the crop hurts: R@1 0.919 -> 0.838 and wrong answers 0.5% -> 1.6%. These photos
  are already cut tight around the part, so a crop can only cut part of it away.

**Crop test B: 1,161 street photos** (step 18, `outputs/part_crop/original/street_summary.csv`).
The carparts-seg TEST photos of real cars (never used to train YOLO). Every outlined part of 64 px
or more becomes a "customer photo": a square 2.5 times the part's size around it, so other parts
and the background are in the frame. 287 are parts the shop has (headlights 156, rims 84,
taillights 46, side mirror 1) and 874 are parts it does not have (bumpers, doors, glass, hood,
trunk). Same CLIP + adapter v2, catalogue photos only (gallery A of section 3), t = 0.83.

| Search with | R@1 | R@5 | Right | Wrong | No Match | FAR |
|---|---|---|---|---|---|---|
| The whole customer photo | 0.174 | 0.202 | 0.7% | 1.4% | 97.9% | 1.3% |
| YOLO crop | 0.279 | 0.345 | 2.1% | **0.3%** | 97.6% | 2.6% |
| Hand-cut crop from the dataset outline (best case) | **0.557** | 0.634 | 13.6% | 0% | 86.4% | 2.1% |

- Here the crop helps: R@1 0.174 -> 0.279, and wrong answers 1.4% -> 0.3%.
- But YOLO is far from the best case (0.557). It found a box on 98.2% of the photos, but the box
  was on the photographed part (overlap IoU >= 0.5) only 30.4% of the time, and 20.2% for the
  parts the shop has. With several parts in one photo, the most confident box is often another
  part: the windscreen, hood or bumper (front glass 78, hood 40, front bumper 40 of the boxes on
  in-stock photos).
- By part, R@1 whole photo -> YOLO crop (hand-cut): headlights 0.167 -> 0.353 (0.628),
  taillights 0.152 -> 0.261 (0.435), rims 0.202 -> 0.155 (0.500). YOLO's box was on the rim
  only 6% of the time.
- At the strict threshold (t = 0.83, tuned on Kaggle photos) almost every street photo gets
  No Match, so "right" is low for all three. Section 3 re-tunes t on street photos and gets 21.6%
  right with hand-cut crops. The hand-cut R@1 here (0.557) is close to section 3's 0.526 on the
  same 287 parts (step 14 saves its crops as JPEG files first; step 18 cuts them in memory).

**What this means for the app.** "Always use the crop" is a bad rule. On tight photos (like Kaggle) it hurts. On a
photo of a whole car it helps, but only when YOLO picks a part that the shop sells, which happened about 1 time in 5.
So the app uses a better rule: YOLOv8 looks at every photo, but only for lights, mirrors and wheels, and its crop is
searched only when CLIP agrees with it. The answer page shows the box. Section 11 has the test of this rule.

## 7. Typed search on REAL data (step 20)

Section 5 again, but everything is real ([REAL_DATA.md](REAL_DATA.md), step 19;
`outputs/real_typed_search/summary.csv`). The catalogue is 1,892 real Amazon.com listings in 49 part
types (`data/catalogue/real_shop_catalogue.csv`). The searches are real Amazon.com customer searches
(ESCI): 111 ask for one of our part types (105 English, 6 Spanish) and 671 mention a part word but ask
for something else ("9 volt batteries", "oil filter wrench"), so they must get No Match. Part numbers:
every catalogue number as printed, and with one slip made by us. No Match: the same 10 folds (5 part
types hidden each time). BGE-M3's real line was chosen on half of the part types (groups 1, 3, 5, 7, 9)
and half of the not-sold searches: the lowest t with FAR <= 10% on 378 searches that must get No Match,
t_text_real = 0.605 (in `code/config.yaml` as `text_threshold_real`; the app uses it with the real catalogue).
The table is the OTHER half, scored once. Word searches count as right with the right part type,
number searches only with the exact listing.

| Searches (test half) | System | Right | Wrong | No answer | FAR |
|---|---|---|---|---|---|
| Real English searches for a type we sell (594 checks, 66 hidden) | keyword (TF-IDF), always answers | 70.7% | 29.3% | 0% | 100% |
| Real English searches | BGE-M3 alone (= first version here) | **88.2%** | 11.8% | 0% | 100% |
| Real English searches | **ours: BGE-M3 + its own line** | 54.5% | **1.3%** | 44.1% | **9.1%** |
| Real searches for things not sold (335) | keyword, BGE-M3 alone, first version | - | - | - | 100% |
| Real searches for things not sold | **ours** | - | - | - | **11.0%** |
| Part number as printed (8,289 checks, 921 hidden) | BGE-M3 alone | 54.2% | 45.8% | 0% | 100% |
| Part number as printed | first version (Progress 4) | 99.6% | 0.4% | 0% | 100% |
| Part number as printed | **ours** | **99.6%** | 0.4% | 0% | **0%** |
| Part number with one slip (8,289 / 921) | first version (Progress 4) | **64.5%** | 35.5% | 0% | 100% |
| Part number with one slip | **ours** | 51.1% | **1.6%** | 47.3% | **0.4%** |
| All real word searches (621 / 404) | first version (Progress 4) | 87.4% | 12.6% | 0% | 100% |
| All real word searches | **ours** | 52.2% | **1.3%** | 46.5% | **10.6%** |

- Real searches are easier for BGE-M3 than our written ones: forced to answer, it picks the right
  type for 88% of them (64% in section 5), and its score separates "we sell it" from "we do not"
  better (AUROC 0.834, against 0.69). Real searches are short and most name the part (89 of the 111
  do): "ram headlights", "04 gmc envoy alternator".
- Its own line cuts wrong answers from 11.8% to 1.3% and FAR from 100% to about 10%. The cost: 44% of
  real English searches get No Match.
- The line chosen on the tuning half held on the test half: FAR 10.6% on all real searches that must
  get No Match (target 10%): 9.1% for hidden types and 11.0% for things not sold.
- Not-sold searches that still got an answer are tools, accessories or other products with a part
  word: "oil filter wrench" -> OIL FILTER, "18mm spark plug socket" -> SPARK PLUG, "auto headlight
  restoration kit" -> HEADLIGHTS, "cooling fan for pc" -> RADIATOR FAN, "hot water heater thermostat"
  -> THERMOSTAT, "remote starters for cars" -> STARTER. Most not-sold searches are about batteries
  (419 of 671 mention one).
- When a type is hidden, a look-alike type answers: "ford f250 tailight" -> HEADLIGHTS, "ram
  headlights" -> TAILLIGHTS, "06 honda odyssey a/c compressor" -> OIL PRESSURE SENSOR.
- Part numbers as printed: 99.6% get the exact listing. The 0.4% "wrong" are kit listings whose number
  field holds two numbers ("E-1840P + 2800B2"), where another listing's number is found first; the
  part type is still right.
- Part numbers with one slip: ours finds 51% (85% on the synthetic numbers of section 5). Real numbers
  are shorter (median 7 letters and digits, against 10), and one slip in a short number drops it below
  the close-match line (similarity 90): found 30% of the time for 6 characters or fewer, 47% for 7-8,
  73% for 9-10, about 100% for 11 or more. The first version finds 64.5% but gives a wrong part for
  35.5%.
- Spanish: only 6 real Spanish searches (3 in the test half), too few for a result. Ours answered
  none of them.

## 8. Photo + label on REAL photos (step 21)

Real product photos with REAL part numbers (step 21, `outputs/real_label/`): the main Amazon
photo of each of the 1,892 real-catalogue listings, shrunk to at most 1024 px (about a phone
photo) and read with PaddleOCR. When a photo shows a part number, it is the real one, and the real
catalogue holds real look-alike numbers of the same brands. CLIP ViT-B/32 + adapter v2 searches the
8,739 catalogue photos; same 10 folds and the same hybrid rule as section 4 and
`find_car_part.py` (t = 0.820-0.840 across folds). 5 photos are near-copies of a Kaggle photo
(CLIP similarity >= 0.97) and are left out: 1,887 photos, 16,983 in-stock checks (1,887 x 9 folds),
FAR on the 1,887 photos when their part type is hidden.

| System | Exact number | Right type, no number | Wrong | No Match | FAR |
|---|---|---|---|---|---|
| image only | 0% | 43.6% | 1.2% | 55.2% | 6.3% |
| **hybrid (ours)** | **4.4%** | 41.3% | 1.4% | 53.0% | 6.4% |

Reading the label (1,887 photos, `outputs/real_label/reading.csv`):

| What | Photos |
|---|---|
| OCR reads any text | 47.3% |
| The listing's own number is read exactly | 3.8% |
| Ours (catalogue matching) finds the right number | 4.5% |
| The fixed pattern of the baseline finds the right number | 1.2% |

- Real studio photos rarely show a readable part number: OCR reads some text on 47% of them, but
  the listing's own number on only 3.8%. So the label route decides for 4.6% of photos (exact
  number 4.1%, close number + image 0.6%), and the hybrid gives the exact listing for 4.4% (83 of
  1,887 products). With simulated readable labels it was 92-100% (section 4): the label step works
  when the photo shows the label, and these photos mostly do not.
- Image search on these photos: right type for 44%, wrong type for 1.2%, No Match for 55%. The
  photos look different from the Kaggle catalogue photos (white background, boxes, several parts
  in one photo), so the score is often below the line.
- The label route adds a few wrong answers: 45 of 786 label answers (6%), from 5 listings whose
  photo shows ANOTHER listing's real number: kits ("HL-7011S x 4 + HL-2148S x 4" reads HL-2148S,
  a listing of its own), a near-same model (a "PC925L" battery photo reads "PC925") and a photo
  that shows a different number from its listing (carburettor "16100-Z0L-862" reads
  "16100-Z0L-853"). The same kit problem as typed numbers (section 7). Wrong answers go from 1.2%
  to 1.4%.
- FAR stays near 6% (target 10%): 119 of the 120 false answers on hidden parts come from the image
  route; 1 comes from a number on the photo that belongs to another catalogue listing.
- The OCR of 1,892 photos took about 1 h 45 min on CPU (4 processes), once; it is saved in
  `outputs/real_label/ocr.csv` and reused.

## 9. Phone photos and labels of real customers (steps 23 and 24)

We found no partner shop in Phnom Penh. This test takes its place: photos that customers took of the part they
received, from public product reviews ([REAL_DATA.md](REAL_DATA.md)). For each photo the part type and the part
number of its listing are known. The photos belong to the customers, so they are used for this study only: they are
not in git and are not shown anywhere.

**The data.** At most 2 photos of each listing, picked at random before any photo was read: 1,992 photos. The
listings are split at random into a TUNING half (998 photos, 551 listings), where everything was chosen, and a TEST
half (994 photos, 551 listings). Every photo with readable text was looked at by eye without seeing what the system
read: 235 photos show a label, a box or a number, and on 96 of them a person can read the listing's own part number.

**The label reader** (tuning half, 121 photos with a label, `outputs/label_photos/tuning.csv`):

| Reader | Right number | Right type | Wrong | No Match | Time |
|---|---|---|---|---|---|
| no label reading | 0% | 10.0% | 0% | 90.0% | 0 s |
| PP-OCRv6 medium | 36.4% | 5.1% | 0.8% | 57.8% | 2.12 s |
| PP-OCRv6 medium + second look upside down | 38.8% | 4.9% | 0.8% | 55.5% | 2.32 s |
| PP-OCRv6 small | 37.2% | 5.4% | 0.8% | 56.6% | 0.64 s |
| **PP-OCRv6 small + second look (ours now)** | **40.5%** | 4.4% | 0.8% | 54.3% | **0.70 s** |

- The small reader is as good as the medium one on our labels and three times faster. The second look reads each
  line that was hard to read again, turned by half a turn, because a box often lies upside down in the photo.
- The change of the reader does no harm on the 1,892 catalogue photos of section 8: it finds the
  own number on 76 photos (72 with the old reader) and the number of another part on 5 (5)
  (`outputs/label_photos/listing.csv`).

**First scoring of the test half, one strict limit** (`outputs/label_photos/first_scoring/`). The limit for
No Match comes from clean studio photos (0.815). It is too strict for phone photos: hands, floors, engines and boxes
make a photo look less like a catalogue photo.

| Photos (test half) | System | Right number | Right type | Wrong | No Match | FAR |
|---|---|---|---|---|---|---|
| All 994 | photo only | 0% | 11.3% | 0.4% | 88.2% | 2.0% |
| All 994 | photo + label | 4.6% | 10.5% | 1.1% | 83.9% | 2.0% |

**A second, lower limit.** On the tuning half we looked for the lowest limit that lets at most 10% of the photos of
missing parts through (the rule of section 1): **0.655** for ViT-L/14 and **0.735** for ViT-B/32
(`--limit`, `outputs/label_photos/limit.csv`). Between the two limits the system says **“Probably ..., please
compare”**. From the strict limit on it is sure, as before. Then the test half was scored a second time. Nothing was
chosen on the test half, but we have seen it twice, so we show both scorings.

| Photos (test half) | System, two limits | Right number | Right type | Wrong | No Match | FAR |
|---|---|---|---|---|---|---|
| All 994 | photo only | 0% | 29.8% | 6.1% | 64.1% | 13.9% |
| All 994 | **photo + label (ours)** | **4.6%** | 28.0% | 6.7% | 60.8% | 13.9% |
| The 114 with a label, a box or a number | photo only | 0% | 32.0% | 2.9% | 65.1% | 4.4% |
| The 114 with a label, a box or a number | **photo + label (ours)** | **28.2%** | 19.4% | 7.7% | 44.7% | 4.4% |
| The 43 where a person can read the own number | photo only | 0% | 37.5% | 0.8% | 61.8% | 2.3% |
| The 43 where a person can read the own number | **photo + label (ours)** | **73.4%** | 8.5% | **0%** | 18.1% | 2.3% |
| Random sample: the part is clearly visible (102 of 240) | **photo + label (ours)** | 5.9% | 50.9% | **2.0%** | 41.3% | 10.8% |
| Random sample: it is not (138 of 240) | photo + label (ours) | 5.1% | 11.3% | 10.5% | 73.2% | 13.8% |

95% ranges (listings drawn again 2,000 times, `outputs/label_photos/final_ranges.csv`): right number when the number
can be read 60.8-85.4%, when a label is visible 19.4-36.9%; right number or type on all photos 29.6-35.6%; FAR
11.7-16.2%.

- **When a person can read the part number, the system finds the exact part on 73% of the photos and never gave a
  wrong one.** This is the best way to use it: take a photo of the label.
- **When the part is clearly in the photo, 57% get the right number or type and 2% a wrong one.** More than half of
  the photos of customers show something else: a whole car, an engine, a box, a detail. There the system mostly says
  No Match (73%), but 10.5% of the answers are wrong.
- **How far can an answer be trusted?** Of the sure answers from the look, 96% are right. Of the “probably” answers,
  76% are right. So the page asks the customer to compare.
- **FAR is above our goal.** It was 9.8% on the tuning half and is 13.9% on the test half (goal: 10%, and 10 to 12% on
  new data). The sure answers alone have 2.0%.
- **The answers with a wrong number** come from 6 photos. We looked at them: on 5 the number we answered is really
  printed in the photo. The customer photographed another version of the product (PH9688 in a review of PH3593A), or a
  list of spare parts of a lawn mower. The sixth label says 34-PC1500 and we answered 34PC1500T. We count all six as
  wrong. The part type is right on all six.

**Against the pipeline we started from** (`--baseline`): the same CLIP model with its photo preparation, no adapter, always
an answer, part numbers found with a fixed pattern. The same 994 photos and the same label text:

| Photos (test half) | System | Right number or type | Wrong | No Match | FAR |
|---|---|---|---|---|---|
| All 994 | before | 39.2% | 60.8% | 0% | 100% |
| All 994 | **ours** | 32.6% | **6.7%** | 60.8% | **13.9%** |
| Part clearly visible (102) | before | 66.4% | 33.6% | 0% | 100% |
| Part clearly visible (102) | **ours** | 56.8% | **2.0%** | 41.3% | **10.8%** |
| Own number readable (43): exact number found | before | 4.7% | | | |
| Own number readable (43): exact number found | **ours** | **73.4%** | 0% | | |

The old pipeline names the right type a little more often, because it answers every photo. The price is a wrong part on 6 of 10
photos, and it never finds the exact part.

**On clean studio photos** (section 1) the lower limit has a price (`--clean-photos`):

| ViT-L/14, 185 clean photos | Right | Wrong | No Match | FAR |
|---|---|---|---|---|
| strict limit | 71.8% | 0.0% | 28.2% | 12.4% |
| with the lower limit | 93.0% | 2.5% | 4.5% | 30.8% |

A studio photo of a part that the shop does not have now gets “Probably ...” or a sure answer in 3 of 10 cases. A shop gets phone
photos, not studio photos, so the limit is chosen for phone photos.

**Own photos of the shop** (`--more-photos`, test half, photo route, no new training). The staff can add photos of
their parts. We tried 0 to 20 customer photos for each part type, drawn from the tuning half:

| Own photos per part type | Sure and right | Sure and wrong | FAR, sure | Right, with “probably” | FAR, with “probably” |
|---|---|---|---|---|---|
| 0 | 11.3% | 0.4% | 2.0% | 29.8% | 13.9% |
| 5 | 13.9% | 1.8% | 3.8% | 29.7% | 14.7% |
| 10 | 15.3% | 2.4% | 4.8% | 29.8% | 15.3% |
| 20 | 17.6% | 2.9% | 6.2% | 30.4% | 16.0% |

- Phone photos look alike because of hands, floors and boxes. If shop photos could give a “probably” answer, FAR would
  rise to 29-40% (tuning half). So a shop photo counts only from the strict limit on.
- Own photos make more answers sure, but they do not find many more parts. They are most useful for a part type that
  the study photos do not have.

**Ideas we tried on the tuning half only** (5 folds by listing, FAR 10%), for later work: training the adapter again
with customer photos gives 33.0-33.5% right instead of 30.5%; adding the part names through CLIP's text side as well
gives up to 37.7%. The app does not use them yet.

**Who marked the photos.** The marks (label visible, number readable, part clearly visible) were made by the AI
assistant of this project, by eye, on contact sheets without the answers of the system
(`data/catalogue/label_photo_marks.csv`, `part_photo_marks.csv`). A team member should check a sample.

## 10. Typed search with part names (step 20, run again 2026-12-22)

Section 7 showed that BGE-M3 gives very short texts a low score: "car battery" reached 0.5999, just under the
line of 0.605, so a shop with 40 batteries answered No Match. We added a small dictionary before the meaning
step ([part_names.py](../code/car_part_retrieval/part_names.py), `data/catalogue/part_type_names.csv`): 280 English and
French names of the 50 part types. The WHOLE text must be a known name; "oil filter wrench" is not one.
The names come from general car knowledge, not from the test searches. Everything else is as in section 7,
and the line, chosen again on the tuning half, stayed at 0.605.

| Real word searches | Half | Right | Wrong | No answer | FAR |
|---|---|---|---|---|---|
| without names | tuning (378 to answer / 378 to reject) | 62.2% | 2.1% | 35.7% | 9.0% |
| **with names (ours now)** | tuning | **64.6%** | 2.1% | 33.3% | 9.8% |
| without names | test (621 / 404) | 52.2% | 1.3% | 46.5% | 10.6% |
| **with names (ours now)** | **test, scored once** | **53.6%** | 1.3% | 45.1% | 11.4% |

- The gain on these searches is small, and we say so: one more search answered in each half. Only 26 of the
  782 real searches are exactly a part name; most have a car in them ("04 gmc envoy alternator").
- FAR goes up by 3 searches on the test half: "battery", "head lamps." and "piston". People on Amazon.com, who
  can buy anything there, meant another product (AA batteries, camping lamps). In a car part shop our answer
  is the useful one, but we count it as wrong, because the labels were fixed before the test.
- Why we keep it: a customer in a shop types short names. It also answers French names without the text model,
  and the shop can add its own names.
- We also tried to take away the car first ("2010 toyota corolla alternator" -> "alternator"). On the tuning half
  it gave no extra right answers and FAR 10.3%, so it was dropped before the test half was scored.

## 11. The complete photo workflow (step 29)

Every photo now goes through the same four steps: (1) YOLOv8 finds and crops the part, (2) the image branch (CLIP and FAISS) and
the text branch (PaddleOCR, BGE-M3 and FAISS) search side by side, (3) both are combined and the candidate parts are put in
order, (4) the answer is a part number, a part type with its parts, or No Match. Three things are new compared with section 9:

1. **YOLOv8 crop.** YOLOv8 looks for the 4 of its parts that are also part types of the shop. The crop is searched when
   YOLOv8 is at least 70% sure, CLIP says the same part type for the crop, and CLIP is more sure of the crop than of the
   whole photo. An answer from a crop is never “sure”, only “Probably”.
2. **Words of the label.** The text of the label also goes through BGE-M3 and FAISS. When the look alone is not
   enough, but the words mean the same part type (limit 0.605 of section 7), the answer is “Probably”.
3. **Order of the parts.** The parts of the found type were shown with the most popular one first. Now the parts whose
   catalogue photo (CLIP) and catalogue text (BGE-M3) are most like the customer's photo come first. Both count the same.

The rules were chosen on the tuning half of section 9 and on the street photos below. Then the test half was scored once.

**A. Phone photos of real customers**, test half, 10 shops, ViT-L/14 (`outputs/photo_workflow/test.csv`). “Exact part
shown” means: the customer's own part is on the answer page (6 parts), by its number or among the parts of the type.

| Photos | System | Right number or type | Wrong | No Match | FAR | Exact part shown |
|---|---|---|---|---|---|---|
| All 994 | section 9 | 32.6% | **6.7%** | 60.8% | **13.9%** | 9.8% |
| All 994 | + YOLOv8 crop | 32.7% | 7.4% | 60.0% | 14.4% | 14.0% |
| All 994 | **+ words = complete workflow** | **33.8%** | 7.4% | 58.9% | 14.8% | **14.6%** |
| The 114 with a label, a box or a number | section 9 | 47.6% | 7.7% | 44.7% | **4.4%** | 29.3% |
| The 114 with a label, a box or a number | **complete workflow** | **54.0%** | 7.7% | 38.3% | 7.0% | **43.5%** |
| The 43 where a person can read the own number | section 9 | 81.9% | 0% | 18.1% | **2.3%** | 73.4% |
| The 43 where a person can read the own number | **complete workflow** | **86.3%** | 0% | 13.7% | 4.7% | **80.4%** |

95% ranges for all 994 photos (`test_ranges.csv`): right 30.8-37.0%, wrong 6.0-8.8%, FAR 12.6-17.1%.

- **The words of the label pay off.** All answers that they added on the test half were right (15 photos). The price is a
  higher FAR on photos with a label (4.4% to 7.0%): the words also fit a similar type when the shop does not have the right one.
- **The new order helps most.** The customer's own part is on the page in 14.6% of all searches instead of 9.8%, and in 43.5%
  instead of 29.3% when a label is in the photo.
- **On these photos the YOLOv8 crop brings nothing.** It is used on 1.8% of the photos, and there it is wrong more often than
  right. The usual reason: the photo shows a wheel, but the customer bought the brake behind it. The page shows the box, so
  the customer sees what was searched and can draw another one.
- **How far can an answer be trusted?** 96% of the sure answers from the look are right, and 75% of the “probably” answers.
- FAR is 14.8%, further above our goal (10 to 12%). The sure answers alone have 2.0%.

The order alone, when the right type is given (test half, `test_order.csv`):

| The customer's own part is ... | the first one | in the first 3 | in the first 6 |
|---|---|---|---|
| all 994 photos: most popular first (before) | 3.6% | 10.7% | 21.4% |
| all 994 photos: look (CLIP) | 8.1% | 19.1% | 28.6% |
| all 994 photos: **look + words (now)** | **11.0%** | **22.3%** | **32.5%** |
| 114 photos with a label: most popular first (before) | 3.5% | 8.8% | 19.3% |
| 114 photos with a label: **look + words (now)** | **28.1%** | **45.6%** | **58.8%** |

A part type has up to 40 parts in the catalogue, so six parts taken by chance would hold the right one about 15% of the time.

**B. Photos of cars in the street**, where a crop should matter (`outputs/photo_workflow/street.csv`): the photos of crop test B in
section 6, all 287 of parts that the shop has and 290 of other parts, drawn at random. All 50 part types are in stock.

| Photo taken of | Searched with | Right type first | Answers | Right | Names a part that is in the photo |
|---|---|---|---|---|---|
| a part of the shop (287) | whole photo | 40.4% | 18 | 15 | 15 |
| a part of the shop (287) | **YOLOv8 crop when it is better** | **54.0%** | 62 | **57** | 58 |
| another car part (290) | whole photo | - | 6 | 0 | 3 |
| another car part (290) | **YOLOv8 crop when it is better** | - | 59 | 0 | 55 |

- **Here the crop is worth it: almost four times more photos get the right answer** (15 to 57 of 287).
- A photo “of a door” often shows a headlight too. YOLOv8 finds the headlight, and the app answers “Probably headlights”. By the rule
  of FAR that is a false answer. But every part of these photos is outlined, so we could check: 113 of all 121 answers (93%) name a
  part that really is in the photo.
- These photos were also used to choose the 70% limit, so they are not an independent test.

**C. Clean photos** (the 185 clean test photos of section 1, `outputs/photo_workflow/clean.csv`), checked at the end with the
finished rules: YOLOv8 finds a light on 3 of the 185 photos and its crop is never used. So all results on clean photos stay
exactly the same (R@1 97.8%). The simple rule of section 6 (always use the crop) made them worse.

**What we tried on the tuning half and did not use** (quick tries, their code is not kept): always searching the crop
(right answers 30.3% to 25.5-30.2%); a lower limit for YOLOv8 (50%: FAR 11.1%); similarity to the catalogue photos mixed into the choice of the part
type (30.5% to 31.0-31.5% at the same FAR); the adapter's vectors for the order of the parts (plain CLIP was better).

### D. The web app itself on all clean test photos

`npm run check -- 185` in `webapp/` asks the running web app all 185 clean test photos, like a visitor would (23.12.2026,
`outputs/live_test/all_test_photos.csv`): **175 right (94.6%), 3 wrong (1.6%), 7 without an answer (3.8%)**, 0.7 s for a photo
in the middle. Part C says 93.0%, because there each of the 10 shops misses 5 part types and the average is taken over the shops;
here the shop has all part types. The page “Test” of the web app shows these numbers next to every test.

## 12. How sure are the numbers? (steps 30 and 31)

Step 30 reads the saved results of the steps above and trains nothing new. All ranges are 95% ranges: Wilson for a simple share,
and 2,000 random draws of whole listings when one customer sent several photos (`outputs/statistics/`).

**A. Clean photos: is the difference real?** 185 test photos, right part type first. The last two columns count the photos that
only one of two systems gets right, with the exact McNemar test.

| CLIP | System | R@1 | 95% range | Only ours right : only this one right | p |
|---|---|---|---|---|---|
| ViT-L/14 | baseline | 84.9% | 79.0-89.3% | 25 : 1 | 0.0000008 |
| ViT-L/14 | plain CLIP | 91.9% | 87.1-95.0% | 12 : 1 | 0.003 |
| ViT-L/14 | **CLIP + adapter (ours)** | **97.8%** | **94.6-99.2%** | | |
| ViT-B/32 | baseline | 70.8% | 63.9-76.9% | 41 : 2 | < 0.0000001 |
| ViT-B/32 | plain CLIP | 83.8% | 77.8-88.4% | 21 : 6 | 0.006 |
| ViT-B/32 | **CLIP + adapter (ours)** | **91.9%** | **87.1-95.0%** | | |

Other ranges (`more_ranges.csv`): clean photos with the strict limit: right 65.6-77.9%, wrong 0-2.0%, FAR 8.1-17.8%. Bad photos: ours
82.4-87.8%, baseline 61.9-70.2%, so 19 points better (15.8-22.5). Search by words: right 42.0-65.2%, wrong 0-3.9%, FAR 8.2-14.6%.

**B. The same rule for all systems.** The baseline answers every photo and ours refuses, so their shares of right answers cannot be
compared directly. Here every system gets its own limit with the same rule (the lowest one with FAR <= 10% on the tuning half),
and only the look decides. 994 phone photos of real customers, test half (`same_rule.csv`):

| System | Limit | Right type first | Right | Wrong | No Match | FAR |
|---|---|---|---|---|---|---|
| baseline | 0.835 | 39.2% | 6.3% | 7.5% | 86.2% | 9.0% |
| plain CLIP | 0.825 | 37.3% | 6.1% | 9.8% | 84.0% | 11.0% |
| **CLIP + adapter (ours)** | 0.655 | **50.2%** | **29.8%** (27.0-32.8) | **6.1%** | 64.1% | 13.9% |

With the same rule our system gives almost five times more right answers. The difference in wrong answers to the baseline (-1.4 points)
is inside its range (-3.3 to +0.4), and our FAR is 4.9 points higher (2.2-7.7): the limit moves less well to new photos.

**C. How many answers can be trusted?** The photos are put in order, the surest answer first (`trade_off.csv`):

| Share of the photos that get an answer | 10% | 20% | 30% | 50% | 100% |
|---|---|---|---|---|---|
| baseline: right among these answers | 49% | 44% | 45% | 45% | 39% |
| plain CLIP | 44% | 43% | 42% | 42% | 37% |
| **CLIP + adapter (ours)** | **97%** | **93%** | **87%** | **74%** | **50%** |

This is the most important effect of the adapter on phone photos: its similarity says when an answer can be trusted. The similarity of plain
CLIP does not.

**D. What the adapter changes.** 373 photos that it never saw. The nearest photo of the own type stays where it was (cosine 0.89 to 0.88), the nearest
photo of a wrong type moves away (0.83 to 0.47). Silhouette, a number for how well the groups are separated: 0.12 to 0.58
(`map_numbers.csv`, `map_points.csv`).

**E. Which mistakes?** 994 phone photos, 10 shops: 549 wrong answers, 85 different kinds. The ten most common kinds make 43% of
them (`mistakes.csv`). The AI assistant of the project looked at the 43 photos behind these ten (`mistakes_by_eye.csv`; a member of the
team should check a sample):

| Why the answer was wrong | Photos |
|---|---|
| The named part really is in the photo (a customer who bought a spoiler shows the whole back of the car: “taillights”) | 23 |
| The two parts look alike (lower control arm and idler arm) | 10 |
| Only a small piece is visible (the plug of a cable) | 7 |
| Another reason | 3 |

**The camera is not the problem.** A model that knows only the light, the contrast, the sharpness, the size of the photo and if there is text in it
cannot guess which of the 1,992 customer photos get the right type (AUROC 0.52, chance is 0.50). The part type alone says more
(0.68), and what the photo shows says much: when the part is clearly visible 52% of the photos get the right type by the look alone and 2% a
wrong one, otherwise 11% and 10% (with the label too: 56% and 3%, otherwise 19% and 11%) (`photo_facts.csv`, `photo_model.csv`, `photo_in_view.csv`).

**F. Is CLIP the right image model?** The plan of the project fixes CLIP. To know what this choice costs, step 31 puts our adapter behind five
image models: the same photos, the same 96 settings on the same tuning photos (`outputs/model_check/`). Recall@1, plain and with our adapter:

| Image model | One photo | Clean photos | Only this one right : only CLIP ViT-L/14 right (p) | Phone photos of customers | Difference to CLIP ViT-L/14 (95% range) |
|---|---|---|---|---|---|
| ResNet-50 | 0.05 s | 88.1% -> 91.4% | 2 : 14 (0.004) | 31.4% -> 34.8% | -15.4 (-18.2 to -12.7) |
| CLIP ViT-B/32 (DEV) | 0.04 s | 83.8% -> 92.4% | 1 : 11 (0.006) | 25.5% -> 37.6% | -12.6 (-14.9 to -10.4) |
| **CLIP ViT-L/14 (used)** | 0.39 s | 91.9% -> **97.8%** | | 37.3% -> **50.2%** | |
| SigLIP ViT-B/16 | 0.09 s | 96.2% -> 98.9% | 2 : 0 (0.5) | 47.7% -> 53.1% | +3.0 (0.7 to 5.0) |
| DINOv2 ViT-B/14 | 0.09 s | 96.2% -> 98.4% | 2 : 1 (1.0) | 52.8% -> 56.7% | +6.5 (4.4 to 8.7) |

- **The adapter makes every model better**, on clean and on phone photos. So the gain comes from the method and not from one special model.
- On clean photos the three best models are equal: they differ by one or two photos of 185.
- On phone photos DINOv2 is better than CLIP, and this is not luck. It is also faster. We say this openly, and we keep CLIP in this version:
  the plan fixes it, and the baseline uses the same CLIP ViT-L/14, so sections 1 to 11 show the effect of our changes and not of another model.
  To use DINOv2, both limits must be chosen again and the complete workflow needs a test with new photos. This is the first step for the next version.
- The test half of the customer photos was used once more for this table. Nothing in the system was chosen with it.
- CLIP ViT-B/32 has 92.4% here and 91.9% in section 1. That is one photo: the tuning ran again on another processor and took 35 instead of 45 epochs.

## What we changed compared with the baseline

| Baseline | Problem we measured | Ours |
|---|---|---|
| Fixed "no match" line 0.35 on `0.75/(1+L2²)` | 0.35 = cosine 0.43, so it never fires; FAR 100% | threshold tuned on validation data, FAR about 11-12% |
| Final score `0.75*image + 0.25*catalogue` | a look-alike photo beats a part number read from the label (its own test checks this) | exact part number first ([code/car_part_retrieval/hybrid_decision.py](../code/car_part_retrieval/hybrid_decision.py)) |
| Part-number regex | misses common formats (Bosch-style 10 digits, 90915-YZZD2, BKR6EIX, K20TT, 15400-PLM-A02) | match OCR text against the catalogue, OCR look-alikes folded (O/0, I/1, S/5, B/8) |
| BGE-M3 text score mixed into one weighted sum (0.4 image + 0.4 text + 0.2 catalogue when OCR is confident), no No Match line of its own | BGE-M3 alone always answers: in our typed-search test it gave a part for 100% of parts not in stock, and a wrong type for 36% of word queries | part numbers first; BGE-M3 only for words, with its own No Match line ([code/car_part_retrieval/typed_search.py](../code/car_part_retrieval/typed_search.py)) |
| Photo validator: reject < 320 px | rejects every image of the Kaggle set (224 px) | tips only, never blocks ([code/car_part_retrieval/photo_tips.py](../code/car_part_retrieval/photo_tips.py)) |
| No evaluation code | no Recall, FAR or CRR numbers | one protocol for all versions ([code/car_part_retrieval/evaluation.py](../code/car_part_retrieval/evaluation.py)) |
| Dataset merge (`merge_datasets.py`) | some classes mapped to wrong names (gasoline filter -> fuel injector, motor -> starter, crown -> engine block, front sprocket -> chain); valid + test merged | separate train / valid / test; clean test and valid without near-copies |

## Limits (say these in the report)

- Bad-photo conditions are made by code. They are repeatable, but real dirt, oil and
  reflections may behave differently.
- The real-photo test covers only 4 of the 50 classes.
- The label test (section 9) uses phone photos of real customers, but of an American online shop, and mostly
  of new parts. Only 43 test photos show the own part number, so its 73% has a wide range (61-85%). Labels
  in a shop in Phnom Penh can be older, dirtier or in other languages. A test in a real shop is still open.
- On phone photos FAR is 14.8% with the complete workflow (13.9% before it), above our goal of 10 to 12%.
- The test half of the customer photos was scored three times: twice in section 9 and once in section 11. Section 12 uses it
  again for the ranges and to compare image models. No rule and no limit was chosen on it.
- Section 5's queries were written by us and its catalogue is synthetic. Section 7 repeats the test
  with real Amazon.com searches and listings, but that is a US online shop, not a Phnom Penh shop:
  105 English and only 6 Spanish searches, no French or Khmer, and most not-sold searches are about
  batteries. Real customers here may type Khmer or mixed-language searches.
- The real listings and searches were sorted into part types by word rules. A final eye check of
  241 unseen listings found 8 (3.3%) under the wrong part type and 4 (1.7%) doubtful
  ([REAL_DATA.md](REAL_DATA.md)). RADIO has only 1 real listing and TRANSMISSION none.
- YOLOv8 knows only the 23 body parts of carparts-seg, and only 4 of our 50 part types are among them (headlights,
  taillights, side mirrors, wheels). For the other 46 types the whole photo or the box of the customer is searched.
