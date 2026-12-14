# Results: senior project vs ours

All numbers come from the scripts in `scripts/` (steps 11-14) and the CSV files they write to
`outputs/`. Re-run the scripts to reproduce them.

Names used below:
- **senior rules**: the senior project's rules ([src/senior_rules.py](../src/senior_rules.py)): their
  photo preprocessing, their score `0.75 / (1 + squared L2)` and their fixed 0.35 "no match" line
  (results are still shown below it). "As built" = with their CLIP model, ViT-L/14.
- **v1**: ours at Progress 4, plain CLIP + a threshold tuned on validation data.
- **v2**: ours now, CLIP + a small adapter ([src/adapter.py](../src/adapter.py)), threshold tuned on
  validation data.
- **Right / wrong**: share of photos of parts the shop HAS that get the right / a wrong answer.
  The rest get "No Match, please retake the photo".
- **FAR**: share of photos of parts the shop does NOT have that still get an answer (always a
  wrong part). CRR = 1 - FAR. Target: FAR <= 10% on the tuning data.

## 1. Kaggle clean test

185 test photos with no near-copy in train. No Match = 10 folds, every class is "not in stock"
once (step 12, `outputs/compare/summary.csv`).

| System | CLIP | R@1 | R@5 | Right | Wrong | FAR | CRR |
|---|---|---|---|---|---|---|---|
| senior rules (as built) | ViT-L/14 | 0.849 | 0.957 | 85.8% | 14.2% | 100% | 0% |
| senior rules | ViT-B/32 | 0.708 | 0.914 | 72.0% | 28.0% | 100% | 0% |
| v1 (Progress 4) | ViT-B/32 | 0.838 | 0.946 | 36.8% | 3.5% | 12.4% | 87.6% |
| **v2** | ViT-B/32 | **0.919** | 0.935 | 64.1% | 0.3% | 11.4% | 88.6% |
| v1 | ViT-L/14 | 0.919 | 0.984 | 48.8% | 2.4% | 11.4% | 88.6% |
| **v2** | ViT-L/14 | **0.978** | 0.984 | 71.8% | 0.0% | 12.4% | 87.6% |

- Over 3 training seeds the adapter gives R@1 0.926 (sd 0.007) on ViT-B/32 and 0.973 (sd 0.004)
  on ViT-L/14 (step 11, `outputs/adapter/<tag>/test_results.csv`).
- On ViT-B/32 the adapter lowers R@5 a little (0.946 -> 0.935) while R@1 goes up 8 points.
- Even if the senior's 0.6 "low confidence" message counted as No Match, their ViT-B/32 rules
  would still give a wrong part for 38.9% of not-in-stock parts; with ViT-L/14 the FAR is 9.2%,
  but then only 29.8% of in-stock photos get the right answer.
- When YOLO finds nothing, the senior system searches with a 70% centre crop: R@1 drops to
  0.405 (ViT-B/32) and 0.632 (ViT-L/14).

## 2. Bad photos

The same 185 photos made dark, overexposed, low contrast, blurry, noisy, low resolution, heavy
JPEG, angled, partly hidden, cluttered, or a mix of these. Average of the 11 conditions
(step 13, `outputs/robustness/`; charts `recall_by_condition*.png`, `wrong_by_condition*.png`).

| System | CLIP | R@1 | R@5 | Right | Wrong | No Match |
|---|---|---|---|---|---|---|
| senior rules (as built) | ViT-L/14 | 0.660 | 0.842 | 66.0% | 34.0% | 0% |
| **v2** | ViT-L/14 | **0.851** | 0.883 | 37.1% | 0.7% | 62.2% |
| senior rules | ViT-B/32 | 0.456 | 0.714 | 45.6% | 54.4% | 0% |
| v1 | ViT-B/32 | 0.534 | 0.772 | 1.8% | 0.7% | 97.5% |
| **v2** | ViT-B/32 | **0.727** | 0.777 | 25.1% | 1.0% | 73.9% |

- Our system is better at rank 1 in every one of the 12 conditions, on both models.
- The senior system never says No Match, so every miss becomes a wrong answer: one in three
  bad photos (as built, ViT-L/14). Ours asks for a better photo instead, so "Right" is lower but
  wrong answers stay at about 1%.
- The worst condition for everyone is "cluttered" (the part on top of another part's photo).
  R@1: senior as built 0.31, ours on ViT-L/14 0.59. Ours still gives a wrong part for 5% of those
  photos (8% on ViT-B/32), against 69% for the senior system.

## 3. Real street photos

carparts-seg TEST photos of real cars: 287 parts the shop has, in 4 of our 50 classes
(headlights, taillights, rims, side mirrors), and 874 parts it does not have (bumpers, doors,
glass, hood, trunk). Thresholds re-tuned on the carparts-seg VAL photos (step 14,
`outputs/real_photos/summary.csv`).

| Gallery | System | R@1 | R@5 | Right | Wrong | FAR |
|---|---|---|---|---|---|---|
| A: catalogue photos only | senior rules | 0.153 | 0.348 | 15.3% | 84.7% | 100% |
| A | v1 | 0.328 | 0.613 | 14.3% | 7.7% | 8.4% |
| A | v2 | 0.526 | 0.585 | 21.6% | 0.3% | 11.1% |
| B: + 3,002 real shop photos | senior rules | 0.882 | 0.986 | 88.2% | 11.8% | 100% |
| B | v1 | 0.948 | 0.983 | 64.5% | 3.1% | 6.8% |
| B | v2 (adapter not retrained) | 0.937 | 0.983 | 42.5% | 0.3% | 11.7% |
| B | **v2 retrained with the shop photos** | **0.965** | 0.976 | **78.4%** | **0.0%** | 13.3% |

- Catalogue-style photos alone do not work well for real photos (gallery A). Adding the shop's
  own real photos to the gallery is the biggest single gain (gallery B).
- Retraining the adapter on catalogue + shop photos takes seconds and is the best real-photo
  system. It also stays good on the Kaggle clean test (R@1 0.941).
- The FAR on the real test photos (13.3%) is a bit above the 10% target set on the VAL photos.
- Side mirror has only 1 test photo after the size filter, so its result means nothing.

## What we changed compared with the senior project

| Senior project | Problem we measured | Ours |
|---|---|---|
| Fixed "no match" line 0.35 on `0.75/(1+L2²)` | 0.35 = cosine 0.43, so it never fires; FAR 100% | threshold tuned on validation data, FAR about 11-12% |
| Final score `0.75*image + 0.25*catalogue` | a look-alike photo beats a part number read from the label (their own test checks this) | exact part number first ([src/fusion.py](../src/fusion.py)) |
| Part-number regex | misses common formats (Bosch-style 10 digits, 90915-YZZD2, BKR6EIX, K20TT, 15400-PLM-A02) | match OCR text against the catalogue, OCR look-alikes folded (O/0, I/1, S/5, B/8) |
| Photo validator: reject < 320 px | rejects every image of the Kaggle set (224 px) | tips only, never blocks ([src/quality.py](../src/quality.py)) |
| No evaluation code | no Recall, FAR or CRR numbers | one protocol for all versions ([src/evalkit.py](../src/evalkit.py)) |
| Dataset merge (`merge_datasets.py`) | some classes mapped to wrong names (gasoline filter -> fuel injector, motor -> starter, crown -> engine block, front sprocket -> chain); valid + test merged | separate train / valid / test; clean test and valid without near-copies |

## Limits (say these in the report)

- Bad-photo conditions are made by code. They are repeatable, but real dirt, oil and
  reflections may behave differently.
- The real-photo test covers only 4 of the 50 classes.
- The hybrid rule (part number first) is unit-tested but not yet measured on real label photos:
  that needs photos of labels with known part numbers.
