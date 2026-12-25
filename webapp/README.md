# The web demo: Car Part Finder

A simple website to show and test the system of the project **Data Analysis and Machine Learning for Car Part Retrieval**.

## Start

Open a terminal and type:

```bash
cd webapp
npm start
```

The browser opens http://localhost:3000. The AI is ready after 10 to 60 seconds (green point at the top right).
To stop: press Ctrl+C in the terminal. If Windows asks “Terminate batch job (Y/N)?”, type `y`.

| Command | What it does |
|---|---|
| `npm start` | Starts the web demo and opens the browser |
| `npm run check` | Asks the real AI the eight demos and 10 test photos, and says “READY” or “NOT READY”. Use it before a presentation |
| `npm run check -- 185` | The same with all 185 test photos (about 3 minutes) |
| `npm test` | Tests the code of the website, about 1 second, without the AI |
| `npm run staff -- sokha` | Makes an account for the staff pages and shows its password once |
| `python pipeline.py` | All tests of the backend and a build ([docs/OPERATIONS.md](../docs/OPERATIONS.md)) |

Only once, on a new computer: install Node.js 22 or newer, type `npm install` in this folder, and set up the Python part
([docs/OPERATIONS.md](../docs/OPERATIONS.md), section 1). After that it works without internet.

## The pages

| Page | What you can do |
|---|---|
| **Demo** | Use your own photo, type a number or words, or press one of the eight demos. Every answer shows its reasons |
| **Test** | Let the AI answer test photos that it has never seen. Every answer is checked and counted. Click on an answer to see why |
| **Results** | The results of the study, before and after, with charts |
| **How it works** | The four steps: YOLOv8, CLIP, PaddleOCR, BGE-M3 and FAISS |
| **Staff pages** | Parts, prices, CSV files, shop photos, reviews, dashboard. They need an account |

## How it is built

```
Browser  ->  frontend: Node.js + Express (port 3000)  ->  backend: Python + FastAPI (port 8010)  ->  SQLite, 1,892 parts
```

`npm start` starts both parts. The AI models are Python programs, so the frontend asks the backend over HTTP.

| Folder or file | What is in it |
|---|---|
| `frontend/server.js` | Starts everything, opens the browser, stops everything |
| `frontend/app.js`, `ai.js`, `engine.js` | The API of the website, the questions to the AI, the start of the Python program |
| `frontend/cases.js`, `demos.json` | The questions with a known answer: the eight demos (change them here) and the test photos |
| `frontend/public/` | The pages in the browser |
| `frontend/test/` | Tests of the website with a stand-in for the AI |
| `backend/` | AI search, database, staff pages, API ([docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md)) |
| `pipeline.py` | Tests, build and release of the backend |
| `var/` | Databases, logs and builds. The system makes this folder by itself |

The numbers of the charts are in `frontend/public/data/results.json`. `python scripts/28_webapp_charts.py` (in `code/`) makes
this file from the result files of the study.

## When something goes wrong

| You see | Do this |
|---|---|
| “Port 3000 is already in use” | The web demo is open already: go to http://localhost:3000 |
| “The AI could not start” | Read the last lines of `var/website/engine.log` |
| “This photo is not on this computer” | The photos are not in git. Copy the folder `demo` from the laptop of a team member |
| The page “Test” has no test photos | Put the photos from Kaggle into `data/raw/kaggle_50_car_parts` |
| It is slow, or the computer hangs | Close other big programs. The AI needs about 4 GB of memory |

Only this computer can open the web demo. For phones on the same Wi-Fi, in PowerShell: `$env:HOST="0.0.0.0"; npm start`, then
open `http://<address of the laptop>:3000` on the phone. Do this only in a network that you trust.
