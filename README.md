<p align="center">
  <img src="docs/images/banner.png" width="100%" alt="Car Part Finder: send a photo, get the right part, or an honest “No match”">
</p>

<h1 align="center">Data Analysis and Machine Learning<br>for Car Part Retrieval</h1>

<p align="center">
  <b>Group 7</b> · Project Practicum · Data Science and Engineering<br>
  Royal University of Phnom Penh · Lecturer: Mr. Chap Chanpiseth
</p>

<p align="center">
  <a href="https://github.com/kimhongty911/PP/actions/workflows/ci.yml"><img src="https://github.com/kimhongty911/PP/actions/workflows/ci.yml/badge.svg" alt="Automatic checks"></a>
  <img src="https://img.shields.io/badge/version-1.2.0-B06E1E" alt="Version 1.2.0">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python 3.12 or newer">
  <img src="https://img.shields.io/badge/Node.js-22%2B-3C873A?logo=nodedotjs&logoColor=white" alt="Node.js 22 or newer">
</p>

<p align="center">
  <a href="report/Final_Report_Car_Part_Retrieval.pdf"><b>Final report</b></a> ·
  <a href="slides/Mid-Term%20PP.pdf"><b>Slides</b></a> ·
  <a href="#results"><b>Results</b></a> ·
  <a href="#start-the-web-demo"><b>Web demo</b></a> ·
  <a href="#documents"><b>Documents</b></a>
</p>

## The problem

A customer has an old car part in the hand, but does not know its name or its number. Many parts look the same, and the wrong
one does not fit the car. About **1 in 5** car parts bought in the USA is sent back
([National Retail Federation](https://nrf.com/media-center/press-releases/428-billion-merchandise-returned-2020), 2020: 19.4%).

**Car Part Finder** is our system for this problem. It looks at a photo of the part, reads its label, and searches a shop list
of 1,892 parts. When it is not sure, it says so.

## Our three goals

| | Goal | Result | Reached? |
|:-:|---|---|:-:|
| **1** | Find the part from a **photo** | Right part type: 98% of clean photos, 50% of customer photos | **Yes** |
| **2** | Say **“No match”** when not sure | Wrong answers on customer photos: from 60.8% (old system) down to 7.4% | **Mostly** |
| **3** | Read the **number** on the label | 73% of the readable numbers found, no wrong number | **Yes** |

## What the customer sees

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/images/result_label.png" alt="Answer page: exact part number PH4967"></td>
    <td align="center" width="33%"><img src="docs/images/result_probably.png" alt="Answer page: probably a headlight"></td>
    <td align="center" width="33%"><img src="docs/images/result_none.png" alt="Answer page: no match, with tips for a better photo"></td>
  </tr>
  <tr>
    <td align="center"><b>Exact part number</b><br>The system read the label.</td>
    <td align="center"><b>Part type</b><br>“Looks like” when sure,<br>“Probably” when less sure.</td>
    <td align="center"><b>No match</b><br>Not sure, so it does not guess.<br>It gives tips for a better photo.</td>
  </tr>
</table>

## How it works

<p align="center">
  <img src="docs/images/four_steps.png" width="100%" alt="Four steps: find with YOLOv8, look with CLIP and our adapter, read with PaddleOCR and BGE-M3, search with FAISS. The answer is a part number, a part type or “No match”.">
</p>

- **Our own training.** We added a small network, the *adapter*, to CLIP and trained it with 8,739 photos of car parts.
- **The number comes first.** A number on the label gives the exact part. Without a number, the look and the words decide.
- **The limit for “No match”** is measured on photos. It is not a guess.
- **A normal laptop is enough.** No internet and no graphics card. 95% of the photo searches take less than 2 seconds.

More pictures and all error cases: [Architecture](docs/ARCHITECTURE.md).

## The data

| Data | Size | Used for |
|---|--:|---|
| [Photos of 50 types of car parts](https://www.kaggle.com/datasets/gpiosenka/car-parts-40-classes) (Kaggle) | 9,112 photos | Training and the clean test |
| Shop list, chosen from 2 million products ([Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)) | 1,892 parts | The parts that we search |
| Photos from real customers (the same source) | 1,992 photos | The hardest test |
| [Photos of whole cars](https://docs.ultralytics.com/datasets/segment/carparts-seg/) (Ultralytics) | 3,833 photos | Training YOLOv8 |
| Real customer searches ([Amazon Science](https://github.com/amazon-science/esci-data)) | 782 searches | Test of the typed search |

**A fair test.** 65 of the 250 test photos were almost the same as a training photo. We removed them, so the clean test has
185 photos. How we collected and cleaned everything: [Data](docs/REAL_DATA.md) and [Shop catalogue](docs/SHOP_CATALOGUE.md).

## Results

<p align="center">
  <img src="docs/images/results.png" width="100%" alt="Goal 1: right answers go from 92 to 98 percent on 185 clean photos and from 37 to 50 percent on 994 customer photos. Goal 2: wrong answers on the customer photos go from 60.8 percent with the old system to 7.4 percent with ours. Goal 3: 73 percent of the readable numbers are found, none wrong, and 99.6 percent of the typed numbers find the exact part.">
</p>

A *right* answer means: the right part type comes first.

**What is not perfect yet**

| Today | Next step |
|---|---|
| The shop does not have the part: 15% false answers (goal: 12%) | Train with customer photos |
| Only our team has tested the system | Test it with 5 to 8 other people |
| We have no partner shop yet | Try it in a shop in Phnom Penh |

All tests, also the ones that did not work well: [Results](docs/RESULTS.md).

## Start the web demo

The web demo is a simple website to show and test the system.

```bash
cd webapp
npm install        # only the first time
npm start          # opens http://localhost:3000
```

<p align="center">
  <img src="docs/images/webapp_test.png" width="100%" alt="The page “Test” of the web demo: 9 of 10 photos right, every answer is checked">
</p>

On the page **Demo** you search with your own photo or words. On the page **Test** the system answers test photos, and every
answer is checked in front of you.

> [!NOTE]
> The trained models are too big for GitHub, and we do not share the Amazon photos. On a new computer, first follow
> [Install once](docs/OPERATIONS.md#1-install-once). All commands of the web demo: [webapp/README.md](webapp/README.md).

## Folders

| Folder | What is in it |
|---|---|
| [`code/`](code) | The AI: one file for each step, and all scripts of the study |
| [`webapp/`](webapp) | The web demo: website (Node.js), search and database (Python) |
| [`data/`](data) | Photos of car parts, and lists of parts, names and searches |
| [`tests/`](tests) | Automatic tests |
| [`docs/`](docs) | All documents of the project |
| [`report/`](report), [`slides/`](slides) | Final report and presentation |
| [`demo/`](demo) | How to show the demo |
| [`outputs/`](outputs) | Results of each step (the trained models are too big for GitHub) |

## Documents

| Topic | Document |
|---|---|
| Report and presentation | [Final report (PDF)](report/Final_Report_Car_Part_Retrieval.pdf) · [Slides (PDF)](slides/Mid-Term%20PP.pdf) |
| What the system must do | [Requirements](docs/REQUIREMENTS.md) · [Quality requirements](docs/NONFUNCTIONAL_REQUIREMENTS.md) · [Which test checks what](docs/TRACEABILITY.md) |
| How it is built | [Architecture](docs/ARCHITECTURE.md) · [Database](docs/DATABASE.md) · [The study, step by step](docs/STUDY.md) |
| Data and results | [Data](docs/REAL_DATA.md) · [Shop catalogue](docs/SHOP_CATALOGUE.md) · [Results](docs/RESULTS.md) |
| How to use it | [User guide](docs/USER_GUIDE.md) · [Install and run](docs/OPERATIONS.md) · [Test with users](docs/USABILITY_TEST.md) |
| The project | [Team](docs/TEAM.md) · [Changes](docs/CHANGELOG.md) |

## Quality

**343 automatic tests** pass. They cover 95% of the backend and of the rules for “No match”. GitHub runs the checks again after every push.

```bash
python -m pytest -n 3 -m "not browser and not models"   # the main tests, about 1 minute
cd webapp && npm test                                   # the website, some seconds
```

## Team

| Member | Main part |
|---|---|
| **Tith Annchhengly** | Data: count and check the photos, copies, catalogue |
| **Ty Kimhong** | Photo search, web demo, releases |
| **Thypheap Sachakponleupragna** | Typed search: numbers, names, meaning |
| **Leang Serminh** | Finding the part (YOLOv8) and reading the label |

<p align="center"><b>“No match” is better than the wrong part.</b></p>
