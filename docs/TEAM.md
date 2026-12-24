# Team: who does what

Project: **Data Analysis and Machine Learning for Car Part Retrieval** (web app: Car Part Finder)

> **Proposal, 22.12.2026.** The team checks this page, changes what is wrong and then deletes this line.
> Empty fields are for the team. Nothing here is made up to fill a gap.

## 1. Roles

| No. | Member | Main part | Files to know best |
|---|---|---|---|
| 01 | Tith Annchhengly | Data: count and check the photos, near copies, catalogue | `code/scripts/count_photos.py`, `code/scripts/06`, `07`, `09`, `19`, [REAL_DATA.md](REAL_DATA.md) |
| 02 | Ty Kimhong | Photo search, web app, releases; owner of the repository | `code/car_part_retrieval/clip_adapter.py`, `webapp/` |
| 03 | Thypheap Sachakponleupragna | Typed search: part numbers, names, meaning | `code/car_part_retrieval/typed_search.py`, `code/scripts/17`, `20` |
| 04 | Leang Serminh | Finding and reading: YOLO crop, label reader | `code/car_part_retrieval/part_detector.py`, `label_reader.py`, `code/scripts/01`, `18`, `24` |

## 2. Key tasks: at least three people can do each one

If one person is ill on the day of the demo, the system must still run. Each person does the task once on the UAT
system while another member watches. Then write the date.

| Task | How | First | Second | Third |
|---|---|---|---|---|
| Start and stop the system | [OPERATIONS.md](OPERATIONS.md), 3 | 02 ____ | 04 ____ | 01 ____ |
| Run all checks and read the result | `python pipeline.py` | 02 ____ | 03 ____ | 04 ____ |
| Make a release, take it back | [OPERATIONS.md](OPERATIONS.md), 4 | 02 ____ | 01 ____ | 03 ____ |
| Put a backup back | [OPERATIONS.md](OPERATIONS.md), 5 | 01 ____ | 02 ____ | 04 ____ |
| Add parts, a CSV file and shop photos | [USER_GUIDE.md](USER_GUIDE.md) | 03 ____ | 01 ____ | 04 ____ |
| Explain “No match” and how the limit was chosen | [RESULTS.md](RESULTS.md), 1 and 10 | 03 ____ | 02 ____ | 01 ____ |

## 3. How we change something

1. Write down what should change and why (an issue on GitHub, or a line in [CHANGELOG.md](CHANGELOG.md)).
2. Work on an own branch; small commits **from the account of the person who did the work**.
3. `python pipeline.py` (in the folder `webapp/`) must be green.
4. Another member reads the change and says yes. Then it goes into the main branch.
5. A changed requirement is also changed in [requirements.csv](requirements.csv) and signed by the supervisor.

## 4. Meetings

Short meeting twice a week, 30 minutes: what is done, what is next, what blocks us.

| Date | Who was there | Decisions | Next steps, by whom |
|---|---|---|---|
| | | | |
