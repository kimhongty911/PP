# Architecture: Car Part Finder

Project: **Data Analysis and Machine Learning for Car Part Retrieval**

How the system is built, how one search runs from start to end, and what happens when something goes wrong.
What it must do is in [REQUIREMENTS.md](REQUIREMENTS.md); the database is in [DATABASE.md](DATABASE.md).

## 1. The system in one picture

```mermaid
flowchart LR
  customer([Customer<br/>phone browser]) -->|photo or words| web
  staff([Shop staff<br/>browser]) -->|parts, photos, checks| web
  program([Other program]) -->|JSON API| web
  subgraph computer[One computer in the shop, no internet needed]
    web[Web app<br/>FastAPI + Jinja2] --> service[Search service]
    service --> photo[Photo engine<br/>YOLOv8, CLIP + adapter, FAISS]
    service --> label[Label engine<br/>PaddleOCR: PP-OCRv6 small]
    service --> text[Text engine<br/>BGE-M3, FAISS]
    service --> rules[Decision rules<br/>number, name, photo, No match]
    web --> db[(SQLite<br/>parts, searches, users)]
    service --> db
    watchdog[Watchdog] --> db
    watchdog --> backups[(Daily backups)]
  end
```

For tests and demos, `npm start` in `webapp/` puts a small website in front of this system: Node.js + Express
(`webapp/frontend/`, port 3000) starts the web app above as its backend (port 8010) and asks it over the JSON API. The
website has the pages Demo, Test, Results and How it works. All answers come from the same search service.

| Layer | Files | Job | Knows about |
|---|---|---|---|
| Website for tests and demos | `webapp/frontend/` | Demo, live test with known answers, charts of the study | Only the JSON API |
| Pages and API | `webapp/backend/routes/`, `templates/`, `static/` | Read the request, call one service, show the result | Services, repositories |
| Service | `webapp/backend/search_service.py` | One search from start to end | Engine interfaces, rules, repositories |
| AI engines | `webapp/backend/engines.py`, `fake_engines.py`; `part_detector.py`, `photo_embeddings.py`, `clip_adapter.py`, `label_reader.py`, `vector_search.py` in `code/car_part_retrieval/` | Photo → crop, photo → vector, photo → text, text → vector, vector → most similar ones | Model files |
| Rules | `code/car_part_retrieval/hybrid_decision.py`, `typed_search.py`, `part_names.py`, `no_match.py`, `photo_tips.py` | Decide: exact number, close number, name, look, meaning, or No match | Nothing: plain functions |
| Data | `webapp/backend/repositories/`, `database.py`, `migrations/` | All SQL is here, nowhere else | SQLite |
| Watching | `webapp/backend/monitoring.py`, `logs.py` | Numbers, alerts, daily backup, log file | Repositories |
| Release | `webapp/pipeline.py`, `webapp/backend/manage.py`, `settings.py` | Test, build, release, go back | All of the above from outside |

The arrows go in one direction only: a page may call the service, but the service does not know that pages exist. So the
same service answers the web page, the JSON API and the tests.

## 2. One photo search

```mermaid
flowchart TD
  start([Photo arrives]) --> own{Sent from our own page,<br/>smaller than 11 MB?}
  own -->|no| e403[403 or 413 page]
  own -->|yes| rate{More than 20 photo<br/>searches in one minute?}
  rate -->|yes| e429[429: please wait N seconds]
  rate -->|no| open{Real JPG, PNG or WebP,<br/>up to 10 MB and 60 megapixels,<br/>at least 32 pixels?}
  open -->|no| e400[Same page with the reason,<br/>nothing is lost]
  open -->|yes| turn[Turn upright, shrink to 2000 px,<br/>forget camera and place data]
  turn --> box{Did the customer<br/>draw a box?}
  box -->|yes| crop[Search only the box<br/>for the look]
  box -->|no| yolo{YOLOv8 finds a light, a mirror<br/>or a wheel, at least 70% sure?}
  yolo -->|no| whole[Search the whole photo]
  yolo -->|yes| both{CLIP says the same type for the crop,<br/>and is more sure than for the whole photo?}
  both -->|no| whole
  both -->|yes| cut[Search the crop.<br/>Never a sure answer]
  subgraph image[Image branch]
    clip[CLIP + adapter → vector] --> faiss[FAISS: most similar gallery photos<br/>+ photos the shop added]
  end
  crop --> clip
  whole --> clip
  cut --> clip
  subgraph text[Text branch]
    ocr[PaddleOCR reads the text on the whole photo;<br/>hard lines a second time, upside down] --> conf[Forget lines with<br/>confidence below 0.60]
    conf --> match[Compare with all part numbers<br/>of the catalogue]
    conf --> bge[BGE-M3: words → vector]
    bge --> faiss2[FAISS: catalogue text with<br/>the most similar meaning]
  end
  turn --> ocr
  faiss2 --> words
  faiss --> shop{Nearest photo was added by the shop:<br/>at or above the strict limit?}
  shop -->|no: ignore that photo| exact
  shop -->|yes, or a study photo| exact
  match --> exact{Is a catalogue number<br/>in the text?}
  exact -->|yes| agree{Does the photo clearly show<br/>another part type?}
  agree -->|no| found[Exact part number]
  agree -->|yes| check[Exact part number,<br/>marked: please check]
  check --> review[(Review list<br/>of the staff)]
  exact -->|no| close{A number one mistake away,<br/>and the photo agrees?}
  close -->|yes| near[Close part number]
  close -->|no| look{How similar is<br/>the nearest photo?}
  look -->|strict limit or more| type[Looks like: part type + its parts]
  look -->|between the two limits| maybe[Probably: part type + its parts,<br/>please compare]
  look -->|below the lower limit| words{Do the words on the label mean<br/>the same type as the look?}
  words -->|yes| maybe
  words -->|no| none[No match + advice for a better photo<br/>+ similar numbers as a hint]
  type --> order[Put the parts of this type in order:<br/>photo and text most like the customer's photo first]
  maybe --> order
  found --> order
  check --> order
  near --> order
  order --> save
  none --> save[Save the search in one transaction] --> page([Answer page: why, how sure,<br/>was this right?])
```

**Two limits.** Each photo model has two measured limits in its settings. The *strict* limit (0.815 for ViT-L/14) comes from
clean studio photos. The *lower* limit (0.655) comes from phone photos of real customers. From the strict limit on the
answer is “Looks like”; between the two it is “Probably”, and the customer is asked to compare. On photos of real customers
96% of the first kind and 75% of the second kind were right ([RESULTS.md](RESULTS.md), section 11).

**Why YOLOv8 is not trusted alone.** It knows the parts of whole cars, and only 4 of them are part types of the shop. On a
close-up a crop only cuts a piece off. So the crop is used when CLIP agrees; on photos of cars in the street that gives almost four
times more right answers. The answer page shows the box, and the customer can draw another one.

**The order of the parts.** A type has up to 40 parts. The similarity of the photo to the catalogue photo of each part (plain CLIP)
and of the label text to its catalogue text (BGE-M3) are added; the ratings decide only when two parts are equal.

**Photos of the shop** count only from the strict limit on. Phone photos look alike because of hands, floors and boxes; with
the lower limit they would answer for too many parts that the shop does not have.

The order is the most important design decision. With one weighted score of look and text, a similar-looking photo could
win against a part number that was read correctly. A printed number is the strongest evidence, so it is checked first.

## 3. One text search

```mermaid
flowchart TD
  start([Words or a number]) --> empty{Any letter or digit?}
  empty -->|no| e400[Same page: please type<br/>a number or a name]
  empty -->|yes| rate{More than 60 text<br/>searches in one minute?}
  rate -->|yes| e429[429: please wait N seconds]
  rate -->|no| exact{Exactly a part number?<br/>spaces, dashes, O/0 do not count}
  exact -->|yes| found[Exact part number]
  exact -->|no| close{One mistake away<br/>from a part number?}
  close -->|yes| mean[Did you mean this one?]
  close -->|no| name{Is the whole text a known<br/>English or French part name?}
  name -->|yes| type[Part type + its parts]
  name -->|no| bge[BGE-M3 compares the meaning<br/>with every part]
  bge --> limit{Similarity at or<br/>above the limit?}
  limit -->|yes| type
  limit -->|no| none[No match<br/>+ similar numbers as a hint]
  found --> save[Save the search] --> page([Answer page])
  mean --> save
  type --> save
  none --> save
```

The cheap and exact steps come first. BGE-M3, the slow step, runs only when the three quick ones found nothing.

## 4. The staff changes the catalogue

```mermaid
flowchart TD
  form([Form or CSV file]) --> who{Signed in, right role,<br/>secret token of our form?}
  who -->|not signed in| e401[Sign-in page]
  who -->|wrong role or token| e403[Not allowed]
  who -->|yes| valid{Every value valid?}
  valid -->|no, form| back[Form again with the reason,<br/>typed values stay]
  valid -->|no, CSV line| list[Line number + reason<br/>in a list, other lines go on]
  valid -->|yes| tx[One transaction: part, brand, cars,<br/>record of the change]
  tx --> ok{Saved?}
  ok -->|same number exists| back
  ok -->|database error| roll[Everything is undone, error page]
  ok -->|yes| count[Trigger: change counter + 1]
  count --> next([The next search sees a new counter<br/>and reads the catalogue again])
```

## 5. Start and stop

1. `python -m backend.manage run` reads the settings of the environment, upgrades the database, and opens the port.
2. Pages work at once. The AI models load in the background (about a minute); `/readyz` answers 503 until all are ready,
   and a search that comes earlier waits for its model.
3. The watchdog wakes up every 15 seconds: it makes the daily backup when it is due and checks six alert rules.
4. Stop: the program finishes the open requests, then ends. It is asked by a file (`stop.request`), so no other program can
   be stopped by mistake.

## 6. Design patterns

| Pattern | Where | Why here |
|---|---|---|
| **Facade** | `SearchService` | Pages, API and tests need one call, not ten steps in the right order |
| **Strategy** | `PhotoEngine`, `LabelEngine`, `TextEngine` with real and stand-in classes | Change a model without touching the search; tests run in seconds without model files. We used it: the PaddleOCR models moved to a faster runtime (ONNX) in one class |
| **Repository** | `webapp/backend/repositories/` | All SQL in one place; pages never write SQL |
| **Factory** | `create_app()`, `build_engines()` | A test gets its own app, database and engines |
| **Lazy loading** | `Engines` | Each model is loaded once, on first use, also when two people ask at the same moment |
| **Immutable snapshot** | `CatalogueIndex.snapshot()` | A search sees one state of the catalogue from start to end, also while the staff saves |
| **Observer (by counter)** | Triggers + `change_counter` | The engines notice a change without the forms knowing about them |
| **Rule table** | `monitoring.RULES` | A new alert is one function and one line |
| **Migrations** | `webapp/backend/migrations/001_…sql` | Old databases are brought up to date step by step, each step whole or not at all |

## 7. What can go wrong, and what happens then

| Problem | What the system does | What people see | Test |
|---|---|---|---|
| The file is not a photo, is empty, too big, or a “zip bomb” | Refused before any model sees it | The reason, next to the form | `test_customer.py`, `test_security.py` |
| YOLOv8 finds the wrong part, or none | CLIP has to agree with the crop; otherwise the whole photo is searched. A crop is never a sure answer | “Probably”, the box in the photo, and a link to draw another box | `test_part_detector.py`, `test_customer.py` |
| No text on the photo | The look decides | Part type or No match | `test_customer.py` |
| The label is read wrong by one letter | Only accepted when the photo agrees | Close part number | `test_hybrid_decision.py`, `test_customer.py` |
| Label and photo disagree | The label wins, the search goes to the review list | “Please check” | `test_customer.py` |
| The photo is not clear, or the part looks a bit like another one | Similarity between the two limits | “Probably”, with pictures to compare | `test_customer.py`, `test_hybrid_decision.py` |
| The shop does not have the part | Similarity under the lower limit | No match + advice | `test_customer.py` |
| A model is not loaded yet | The search waits; `/readyz` says 503 | A slower first answer | `test_running.py` |
| A model cannot be loaded | Critical alert after 5 minutes, logged | Alert on every staff page | `test_running.py` |
| An error inside the program | The transaction is undone, the error is logged with a request id | A friendly page with a way back | `test_running.py` |
| The database file is gone or damaged | Plain error text; restore with one command | “Something went wrong on our side” | `test_running.py`, `test_database.py` |
| Two staff members save the same number | The second one is refused by the database itself | The reason in the form | `test_staff.py`, `test_database.py` |
| The computer stops while saving | SQLite undoes the half transaction at the next start | Nothing missing except that one change | `test_database.py` |
| Too many requests from one visitor | 429 with the seconds to wait | “Please wait” | `test_security.py` |
| Disk almost full, old backup, many errors, slow searches | An alert opens, and closes when the problem is over | Message on the staff pages within 15 s | `test_running.py` |
| A new version is broken | The release goes back to the old version and the old data | Nothing | `test_pipeline.py` |

## 8. Security

| Danger | Protection | File |
|---|---|---|
| Stolen passwords | scrypt with a random salt; at least 10 characters; common ones refused | `security.py` |
| Guessing passwords | 5 tries per minute; same answer and same time for a wrong name and a wrong password | `routes/staff.py` |
| Stolen session | Random 256-bit token; only its SHA-256 is saved; HttpOnly and SameSite cookie; ends after 8 hours or at sign-out | `security.py` |
| Forms sent from another website | Origin check on every POST and a secret token in every staff form | `app.py`, `pages.py` |
| Code in a part name or comment | Jinja2 escapes everything; the browser may run only our own script files (CSP) | `security.py` |
| SQL injection | Values only through `?` parameters | `repositories/` |
| Dangerous uploads | The real file type is checked, pixels are limited, the photo is saved again under a random name | `uploads.py` |
| Formulas in the CSV export | A `'` is put in front of `=`, `+`, `-`, `@` | `catalogue_files.py` |
| Staff pages without rights | Every staff route asks for the role | `pages.py` |

## 9. Speed

- The models are loaded once and kept in memory. CLIP's text half is thrown away after loading (0.5 GB less memory).
- FAISS compares a photo with all 8,739 gallery photos in 0.8 milliseconds, so no approximate index is needed.
- The label reader needs 0.7 s for one photo on 8 processor threads and about 1 GB of memory, which stays the same after
  100 photos.
- The vector of a part is computed once and saved; only new or changed parts are computed again.
- The catalogue page uses indexes and a full-text index; its speed with 100,000 parts is in
  [DATABASE.md](DATABASE.md).
- Measured times are in [NONFUNCTIONAL_REQUIREMENTS.md](NONFUNCTIONAL_REQUIREMENTS.md) (NFR-01, NFR-03).

## 10. Why these tools

| Choice | Other option | Reason |
|---|---|---|
| Server-made pages (Jinja2), JavaScript only as a help | React app | Works on old phones and without JavaScript; one language for the team; nothing to build |
| SQLite | PostgreSQL | One shop, one computer: nothing to install or look after, a backup is one file. SQL and schema are standard, so a move later is small |
| FAISS flat index, for photos and for texts | Vector database | 8,739 photos and 1,892 texts: exact search is already instant |
| Fixed order of rules | One weighted score | A number that was read correctly can never lose; every answer can be explained |
| No match with a measured limit | Always show the best guess | A wrong part costs money and trust |
| PaddleOCR models (PP-OCRv6) in ONNX Runtime | The same models in the PaddleOCR package | 0.7 s instead of 15 to 17 s for one photo, and no crashes of the whole program |
| PP-OCRv6 “small” | “medium” | On our label photos it reads as many numbers, in a third of the time |
