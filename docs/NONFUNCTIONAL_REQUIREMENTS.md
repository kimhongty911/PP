# Non-Functional Requirements: Car Part Finder

Project: **Data Analysis and Machine Learning for Car Part Retrieval**

| Date | Version | Revision description | Author |
|---|---|---|---|
| 22.12.2026 | 1.0 | First full version | Group 7 |
| 23.12.2026 | 1.1 | NFR-01 and NFR-02 measured again with the complete photo workflow | Group 7 |

## 1. Introduction

Functional requirements say *what* the system does ([REQUIREMENTS.md](REQUIREMENTS.md)). This document says *how well*
it must do it, and how we check it. Measured results are in the last line of each table. They come from scripts that
anyone can run again.

## 2. Overview

Each requirement has the same parts: scenario, requirement, constraints, verification method, notes and the measured
result.
“Project laptop” means: Windows 11, 32 processor threads, 16 GB memory, no graphics card used.

## 3. Referenced documents

ISO/IEC 25010:2023 (quality of software), WCAG 2.2 (accessibility), OWASP Top 10 (security),
J. Brooke, “SUS: a quick and dirty usability scale” (1996).

## 4. Non-functional requirements

### NFR-01 Speed

| | |
|---|---|
| **Scenario** | A customer stands in the shop with the old part in the hand and sends a photo with a phone. |
| **Requirement** | 95% of photo searches with label reading take at most **10 s**, 95% of text searches at most **2 s**, 95% of the other pages at most **1 s**. |
| **Constraints** | Project laptop, no graphics card, best model (CLIP ViT-L/14), real catalogue with 1,892 parts. The time of the phone network is not counted. |
| **Verification method** | `python scripts/25_speed_test.py --real`: 60 phone photos of real customers, 60 real search texts, 30 part numbers and 35 pages are asked over HTTP. |
| **Notes** | One photo at a time is worked on, so memory use stays the same. With 4 photos at the same moment, the last customer waits longest. |
| **Measured result** | **Met** (23.12.2026, with YOLOv8, CLIP, PaddleOCR, BGE-M3 and FAISS for every photo). Photo search: half take at most 0.95 s, 95% at most **1.55 s**, the slowest 2.0 s. Text search by words: 95% at most **0.12 s**, by number 0.04 s. Other pages: 95% at most **0.03 s**. With 4 visitors at the same moment, 95% of the photo searches take at most 4.5 s. File: `outputs/speed/real.csv`. |

### NFR-02 Right answers and few false ones

| | |
|---|---|
| **Scenario** | The photo shows a part that the shop does not sell. A wrong “yes” costs money and trust. |
| **Requirement** | At most **10 to 12%** of the photos of parts that the shop does not have get an answer (FAR). When the label can be read, the exact number is found. |
| **Constraints** | Measured on data that was not used to choose anything: clean test photos, and the test half of the label photos. |
| **Verification method** | Two scripts in `code/scripts/`: step 12 (clean photos, 10 shops that each miss 5 part types) and step 29 with `--half test` (photos of real customers). |
| **Notes** | The limits are chosen on tuning data so that FAR is at most 10% there. On new data it can be a little higher, so the requirement says 10 to 12%. |
| **Measured result** | **Partly met.** Sure answers: FAR 2.0% on photos of real customers and 12.4% on clean studio photos. Sure and “Probably” answers together: FAR **14.8%** on photos of real customers (95% range 12.6 to 17.1%) and 30.8% on clean studio photos, both above the goal. When a person can read the part number, the exact number is found on **73%** of the photos (95% range 61 to 85%), and no number was wrong. |

### NFR-03 Many parts

| | |
|---|---|
| **Scenario** | A big shop has 100,000 parts instead of 1,892. |
| **Requirement** | With **100,000 parts**, a page of the catalogue is ready in at most **0.5 s** and a part number is found in at most **1 s**. |
| **Constraints** | One computer, SQLite. The AI models are not part of this test: they need the same time for any size of the catalogue. |
| **Verification method** | `python scripts/25_speed_test.py --many-parts` makes the 100,000 parts and measures every kind of page. |
| **Notes** | The meaning search looks at all parts at once; it is fast enough up to this size. |
| **Measured result** | **Met** (22.12.2026). Every kind of catalogue page: 95% at most **0.03 s**. A part number: **0.03 s**, one with a mistake 0.07 s. The hardest label (38 lines and no number of ours) needs 0.43 s. File: `outputs/speed/many_parts.csv`. |

### NFR-04 Easy to use on a phone

| | |
|---|---|
| **Scenario** | A customer opens the page for the first time, on a small phone, and gets no help. |
| **Requirement** | All pages work from **320 to 1280 pixels** without sideways scrolling. Test users reach a **SUS score of 85** or more and finish at least **90%** of the tasks. |
| **Constraints** | Chrome, Edge, Firefox or Safari of the last three years. It also works when JavaScript is off. |
| **Verification method** | Every page at 4 sizes in `tests/web/test_browser.py`. The test with 5 to 8 people: [USABILITY_TEST.md](USABILITY_TEST.md). |
| **Notes** | Only real people can give the SUS score. It is never estimated. |
| **Measured result** | **Half measured.** Screen sizes: **met**, 19 pages at 320, 390, 820 and 1280 pixels, nothing scrolls sideways. This was tested in Chrome only. Test with people: **not done yet**, so there is no SUS score. |

### NFR-05 Accessible

| | |
|---|---|
| **Scenario** | A user cannot use a mouse, or uses a screen reader, or sees colours badly. |
| **Requirement** | The pages meet **WCAG 2.2 level AA**. Everything can be done with the keyboard only. |
| **Constraints** | A program can check only a part of WCAG. A test with a real screen reader is not done. |
| **Verification method** | axe-core on every page (phone and desktop, customer and staff), and a whole search with the keyboard in `tests/web/test_browser.py`. |
| **Notes** | A colour is never the only sign: each state also has a word. |
| **Measured result** | **Met, as far as a program can check** (22.12.2026): axe-core finds no problem on 19 pages, on a phone and on a desktop. A whole search with the keyboard only works. |

### NFR-06 Secure

| | |
|---|---|
| **Scenario** | Somebody sends a harmful file, guesses passwords, or puts a script into a comment. |
| **Requirement** | Passwords are stored as **slow hashes** (scrypt). Forms, uploads and texts from outside cannot harm the system or other users. |
| **Constraints** | Inside the shop's Wi-Fi without HTTPS. For the internet, a web server with HTTPS must stand in front. |
| **Verification method** | `tests/web/test_security.py`: wrong files, too big pictures, scripts in texts, SQL in texts, forged forms, many passwords, pages without permission. |
| **Notes** | The rules are listed in [ARCHITECTURE.md](ARCHITECTURE.md). There was no test by an outside security expert. |
| **Measured result** | **Met** (22.12.2026): all 38 security tests pass. |

### NFR-07 Private

| | |
|---|---|
| **Scenario** | The customer's photo also shows a face, a home or a number plate. |
| **Requirement** | A photo is kept **only when the customer agrees**, and then **without place and camera data**. No photo leaves the shop's computer. |
| **Constraints** | Photos that were kept can be seen by the staff. |
| **Verification method** | `tests/web/test_security.py` looks at the stored files. The test with the real models runs without internet, so nothing can be sent away. |
| **Notes** | No name and no phone number of a customer is ever asked. |
| **Measured result** | **Met** (22.12.2026): the stored files have no place and camera data, and nothing is stored without the tick. The real models work with every connection to other computers cut. |

### NFR-08 Reliable

| | |
|---|---|
| **Scenario** | The power goes off, the disk is full, or a file is damaged. |
| **Requirement** | An error never shows a blank page and never saves half of a change. A lost database is **back in 5 minutes** with **at most 24 hours** of data missing. |
| **Constraints** | One computer. The backup must also be copied to another disk (see [OPERATIONS.md](OPERATIONS.md)). |
| **Verification method** | Tests that break things on purpose in `tests/web/test_database.py` and `test_running.py`. The way back with the real database is timed: [DATABASE.md](DATABASE.md), section 7. |
| **Notes** | Six alert rules look at the system every 15 seconds. |
| **Measured result** | **Met** (22.12.2026). The database of UAT was taken away on purpose. The backup was back in **0.3 s**, and the system answered again **10 s** later. Lost: the 19 searches made after the backup. All 45 tests that break things on purpose pass. |

### NFR-09 Easy to maintain

| | |
|---|---|
| **Scenario** | Next year another team works on the code. |
| **Requirement** | At least **80%** of the code is covered by automatic tests, the linter finds nothing, and the average complexity is **A** (5 or less). |
| **Constraints** | The study scripts (`code/scripts/`) are measured by their results, not by coverage. |
| **Verification method** | `python pipeline.py` (in `webapp/`) stops when one of the three is not reached. |
| **Notes** | Each requirement is linked to its code and tests: [TRACEABILITY.md](TRACEABILITY.md). |
| **Measured result** | **Met** (22.12.2026): coverage **95%**, no findings of the linter, average complexity **A (2.8)**. |

### NFR-10 Works without internet

| | |
|---|---|
| **Scenario** | The internet of the shop is down for a day. |
| **Requirement** | After the installation the system needs **no internet**. |
| **Constraints** | The model files are copied once. |
| **Verification method** | `tests/web/test_real_models.py` and `code/scripts/25_speed_test.py --real` cut every connection to other computers. The browser tests fail when a page asks for anything outside. |
| **Notes** | Fonts and scripts are part of the program; nothing is loaded from other web sites. |
| **Measured result** | **Met** (23.12.2026): all 8 tests with the real models pass while connections to other computers are cut, and no page asks for anything outside. |

### NFR-11 Separate systems

| | |
|---|---|
| **Scenario** | A new version has a mistake. |
| **Requirement** | DEV, UAT and PROD have their own **port, database, photos and logs**. PROD only gets a **build that passed UAT**. |
| **Constraints** | All three can run on one computer, but only one or two at the same time (memory). |
| **Verification method** | `tests/test_pipeline.py`, and the record of every release in [evidence/pipeline_runs.csv](evidence/pipeline_runs.csv). |
| **Notes** | A release that fails its first questions goes back by itself to the old version and the old data. |
| **Measured result** | **Met for DEV and UAT** (23.12.2026): 8 of 8 releases to DEV and UAT passed their first questions; both run version 1.2.0. Every run is in the record, also the failed ones. While the code was still changing, 5 of the first 10 runs passed and the others were stopped by a failed check, so nothing wrong was released. Then the finished code ran 20 times in a row: **20 of 20 runs passed** (goal: at least 95%). PROD is not released yet: it needs the name of a person who agrees. |
