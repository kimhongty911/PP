# Running Car Part Finder

Project: **Data Analysis and Machine Learning for Car Part Retrieval**

For the person who installs, starts, updates and looks after the system. Type the commands of the web app in the folder
`webapp/` and the commands of the study in the folder `code/`, with the Python of the project (here written as `python`).

## 1. Install once

| Step | Command | Time |
|---|---|---|
| 1. Python 3.12 or newer, then the libraries | in `code/`: `python -m pip install -r requirements.txt` | 10 min |
| 2. The model files that we trained or prepared (not in git: too big) | copy the folder `outputs` from a team member | |
| 3. The label reader files (31 MB) | in `code/`: `python scripts/24_label_photo_test.py --get-models` | 1 min |
| 4. CLIP and BGE-M3 are downloaded at the first start; after that no internet is needed | in `code/`: `python find_car_part.py --text "car battery"` | 10 min |
| 5. Node.js 22 or newer, then the library of the website | in `webapp/`: `npm install` | 1 min |

**Start for a test or a demo:** `npm start` in the folder `webapp/`. The browser opens, and the first start makes the
database by itself. `npm run staff -- your_name` makes an account for the staff pages. More: [webapp/README.md](../webapp/README.md).

The rest of this page is about running the system in a shop, with releases and backups.

## 2. Three separate systems

| | DEV | UAT | PROD |
|---|---|---|---|
| For | Developers | Team and test users try a new version | Customers and staff |
| Address | http://127.0.0.1:8001 | http://127.0.0.1:8002 | http://127.0.0.1:8000 |
| Photo model | CLIP ViT-B/32 (fast) | CLIP ViT-L/14 (best) | CLIP ViT-L/14 (best) |
| Database, photos, logs, backups | `webapp/var/dev/` | `webapp/var/uat/` | `webapp/var/prod/` |
| First database | `python -m backend.manage setup --env dev` | made by the first release | made by the first release |
| First admin; the password is shown once | `python -m backend.manage add-user --env dev --name your_name --role admin` | the same with `--env uat` | the same with `--env prod` |
| Gets a new version from | `pipeline.py --to dev` | `pipeline.py --to uat` | only the build that passed UAT |

Settings are in `webapp/backend/environments/<env>.env`. A setting in the computer's own environment (`CPF_...`) wins, so
secrets are never written into a file of the project.

**Phones in the shop.** Set `CPF_HOST=0.0.0.0` and open `http://<name of the computer>:8000` on a phone in the same Wi-Fi.
Outside a trusted Wi-Fi, put a web server with HTTPS in front and set `CPF_SECURE_COOKIES=true`.

## 3. Every day

| Task | Command or page |
|---|---|
| Start | `python pipeline.py --start prod` (opens the browser when all models are ready) |
| Stop | `python pipeline.py --stop prod` |
| Is it healthy? | Staff → System, or `/healthz` (program and database) and `/readyz` (models) |
| Numbers for Prometheus or Grafana | `/metrics`, only from the same computer |
| Log | `webapp/var/prod/logs/app.log`: one JSON line for each request, with a request id |

## 4. A new version

```mermaid
flowchart TD
  code([Changed code]) --> checks
  subgraph checks[Three checks side by side]
    lint[Style and complexity]
    tests[Automatic tests<br/>coverage at least 80%]
    browser[Tests in a real browser]
  end
  checks -->|one fails| stop1[Stop: nothing is built]
  checks -->|all pass| build[Build: one zip with code and models,<br/>a check sum for every file]
  build --> dev[Release to DEV] --> uat[Release to UAT] --> people{The team and<br/>test users agree?}
  people -->|no| code
  people -->|yes, with a name| prod[Release the same zip to PROD]
```

Every release does the same steps:

```mermaid
flowchart LR
  a[Unpack, compare<br/>check sums] --> b[Stop the old version] --> c[Back up the database] --> d[Upgrade the database]
  d --> e[Start, wait until<br/>all models are ready] --> f[Ask questions with<br/>known answers]
  f -->|all right| g([Released])
  f -->|anything wrong| h[Put the backup back,<br/>start the old version] --> i([Nothing changed])
```

```bash
python pipeline.py                                  # checks and a build
python pipeline.py --to uat                         # also DEV and UAT
python pipeline.py --to prod --approved-by "Name"   # the build that passed UAT, with the name of the person who agreed
python pipeline.py --history                        # every run, also the failed ones
python pipeline.py --one-by-one                     # one check after the other, when the computer has little free memory
```

Each step of each run is written to [evidence/pipeline_runs.csv](evidence/pipeline_runs.csv). GitHub runs the same checks
with stand-in models at every push (`.github/workflows/ci.yml`).

## 5. Backup and recovery

A backup is made every day, before each release, and by button (Staff → System). Copy the newest file in
`webapp/var/prod/backups/` to another disk once a week: a backup on the same disk does not help when the disk is broken.

| Problem | What to do |
|---|---|
| The database is lost or damaged | `python pipeline.py --stop prod`, then `python -m backend.manage restore --env prod`, then start |
| A day of wrong changes | The same with `--file parts_<date>.db` |
| Is a backup good? | It is checked when it is made. `restore` refuses a damaged file |

Measured recovery time: see [DATABASE.md](DATABASE.md), section 7.

## 6. Alerts

The system checks itself every 15 seconds. An alert is shown on every staff page, written to the log, and sent to
`CPF_ALERT_WEBHOOK_URL` when that is set. It closes by itself when the problem is over.

| Alert | Opens when | What to do |
|---|---|---|
| errors (critical) | 3 or more requests and at least 5% failed in 5 minutes | Look for `error in` in the log; go back to the last version if it began with a release |
| slow searches | 95% of the photo searches take more than 10 s (15 minutes) | Close other programs; use `CPF_CLIP_TAG=original` on an old computer |
| many no match | More than 85% of the last 50 searches found nothing | Is the catalogue complete? Look at the dashboard: what was asked? |
| models not loaded (critical) | A model is missing 5 minutes after the start | Look in `start.log`; a model file is missing or the memory is full |
| disk almost full (critical) | Less than 1 GB free | Delete old builds in `webapp/var/builds` and old releases in `webapp/var/<env>/app` |
| old backup | No backup for two days | Is the disk full or read-only? Press “Make a backup now” |

## 7. Changing the AI part

| Change | How |
|---|---|
| New photos of a part the shop has | Staff → Shop photos. No training, found at once |
| New parts, prices, stock | Staff → Parts or CSV |
| A new name people use for a part | Add a line to `data/catalogue/part_type_names.csv`, then run `setup` again |
| Train the adapter again | Scripts 10 to 12 in `code/scripts/`, look at the results, then `pipeline.py --to uat` |
| Another limit for “Probably” or “No match” | Never by hand: they are measured (scripts 12, 20 and 24) |

## 8. When something does not work

| You see | Reason and help |
|---|---|
| `port 8000 is in use already` | The system runs already. `python pipeline.py --stop prod` |
| “The system is still starting” or a slow first search | The models need about a minute after the start |
| `Label reader files not found` | Step 3 of the installation is missing |
| “This page is for the shop staff” after some hours | A sign-in ends after 8 hours. Sign in again |
| Forgotten password | An admin gives a new one (System → Accounts), or `add-user` with the same name |
