# Usability test: can people use it without help?

This checks NFR-04. The goal: a SUS score of 85 or more, and at least 90% of the tasks finished.

**Status: ready to run, not done yet.** The sheet in `docs/evidence/usability_answers.csv` is empty. Only answers of real
people go in there.

## 1. Who and where

- **5 to 8 people** who did not build the system. The best mix: 3 to 5 customers (somebody who drives or repairs a car or
  motorbike) and 2 people who could work in a shop.
- On their own phone, or on the laptop. Use the UAT system: `python pipeline.py --start uat` in the folder `webapp/`.
- About 20 minutes for each person. One team member reads the tasks, another one writes. **Do not help.**
- Before the start say: “We test the page, not you. Please say what you think. You can stop at any time.”
  Write no names, only P1, P2, …

## 2. Tasks

| No. | Say this | It is done when | Limit |
|---|---|---|---|
| T1 | “You have this box in your hand. Find this part on the page.” (give the photo `2_oil_filter_label.jpg`) | The page of FRAM PH4967 or its answer is open | 2 min |
| T2 | “Your friend writes: I need PH 4967. Find it.” | The same part is found by typing | 1 min |
| T3 | “You need new brake pads but have no number. What does the shop have?” | A list of brake pads is open | 1 min |
| T4 | “This photo shows a part and a hand and a floor. Search only with the part.” | A box is drawn and the search is sent | 2 min |
| T5 | “Here is a photo of something the shop does not have. What would you do now?” | The person explains “No match” in their own words and does one of the tips | 2 min |
| T6 | “The answer was wrong. Tell the shop.” | “No, wrong” is sent | 1 min |
| S1 (shop people) | “A new battery came in. Put it in the catalogue.” (give number, name and price on paper) | The new part is found by the search | 4 min |
| S2 (shop people) | “A customer said an answer was wrong. Deal with it.” | The review is closed with a note | 2 min |

For each task write: finished (yes / with problems / no), seconds, and what went wrong.

## 3. Questions after the tasks (SUS)

Say: “Please answer quickly, 1 = I do not agree at all, 5 = I fully agree.”

| No. | Question | 1–5 |
|---|---|---|
| 1 | I think that I would like to use this system often. | |
| 2 | I found the system more complicated than needed. | |
| 3 | I thought the system was easy to use. | |
| 4 | I think that I would need help from a technical person to use this system. | |
| 5 | I found that the parts of this system fit together well. | |
| 6 | I thought there was too much in this system that did not fit together. | |
| 7 | I think that most people would learn to use this system very quickly. | |
| 8 | I found the system very awkward to use. | |
| 9 | I felt very sure when I used the system. | |
| 10 | I needed to learn a lot before I could start with this system. | |

Then ask: “What was the best? What was the worst? What is missing?”

**Score of one person**: questions 1, 3, 5, 7, 9 give *answer − 1*; questions 2, 4, 6, 8, 10 give *5 − answer*.
Add the ten numbers and multiply by 2.5. The result is 0 to 100. The questions follow J. Brooke (1996).

## 4. Results

Fill in `docs/evidence/usability_answers.csv` (one line for each person), then run:

```bash
cd code
python scripts/26_usability_result.py
```

It writes the mean SUS score, the share of finished tasks and the problems into this document, below this line.

<!-- result:start -->
No results yet.
<!-- result:end -->

## 5. What we already checked without test users

These checks do not replace people. They find the problems that a program can find:

- Every page at 320, 390, 820 and 1280 pixels: nothing scrolls sideways (`tests/web/test_browser.py`).
- WCAG 2.2 AA with axe-core on every page, on a phone and on a desktop: no findings. This includes the size of buttons
  and links (at least 24 × 24 pixels, or enough space around them).
- A whole photo search with the keyboard only, and one without JavaScript.
- Every mistake (wrong file, empty text, wrong number, no permission) gives a message that says what to do.
