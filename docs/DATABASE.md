# Database: Car Part Finder

Project: **Data Analysis and Machine Learning for Car Part Retrieval**

SQLite, one file per environment (`webapp/var/<env>/parts.db`). The schema is in numbered files in `webapp/backend/migrations/`; all
SQL of the program is in `webapp/backend/repositories/`.

## 1. Diagram

```mermaid
erDiagram
  part_type ||--o{ part : "is the type of"
  part_type ||--o{ part_type_name : "is also called"
  brand |o--o{ part : makes
  data_source |o--o{ part : "comes from"
  part ||--o{ part_fitment : fits
  vehicle ||--o{ part_fitment : "is fitted by"
  part ||--o| part_vector : "has a meaning vector"
  part ||--o| part_photo_vector : "has a photo vector"
  part_type ||--o{ gallery_photo : "shop photos of"
  app_user |o--o{ gallery_photo : added
  app_user ||--o{ user_session : "is signed in with"
  part_type |o--o{ search : "is the answer of"
  search ||--o{ search_candidate : "similar types"
  part_type ||--o{ search_candidate : ""
  search ||--o{ search_part : shows
  part ||--o{ search_part : ""
  search ||--o{ search_label_line : "text on the label"
  search ||--o| search_found_part : "found by YOLOv8"
  part_type ||--o{ search_found_part : ""
  search ||--o{ search_tip : "advice"
  search ||--o| feedback : "right or wrong"
  search ||--o| review_task : "must be checked"
  app_user |o--o{ review_task : closed
  app_user |o--o{ audit_log : did

  part {
    int part_id PK
    text part_number
    text number_key UK "no spaces or dashes, O=0 I=1 S=5 B=8"
    int part_type_id FK
    int brand_id FK
    int source_id FK
    text name
    real price_usd
    int stock_quantity "empty = not known"
    int is_active
  }
  part_type {
    int part_type_id PK
    text code UK "class of the image model"
    text display_name
  }
  part_type_name {
    text name_key PK
    text name
    text language
    int part_type_id FK
  }
  brand {
    int brand_id PK
    text name UK
  }
  vehicle {
    int vehicle_id PK
    text make "UK with model"
    text model
  }
  part_fitment {
    int part_id PK, FK
    int vehicle_id PK, FK
    int year_from PK
    int year_to
  }
  app_user {
    int user_id PK
    text username UK
    text password_hash
    text role
    int is_active
  }
  search {
    text search_id PK
    text kind "photo or text"
    text query_text
    text status "MATCH or NO MATCH"
    text route "which evidence decided"
    real score
    real threshold
    int part_type_id FK
    int needs_check
    int duration_ms
    text created_at
  }
  feedback {
    text search_id PK, FK
    int is_right
    text comment
  }
  review_task {
    int review_id PK
    text search_id FK, UK
    text reason
    text status
    int resolved_by FK
  }
  gallery_photo {
    int photo_id PK
    int part_type_id FK
    text sha256 UK
    blob embedding
    int added_by FK
  }
```

Not in the diagram, because they have no links to the others: `alert_event` (alerts and when they were solved),
`change_counter` (tells the search engines that something changed), `schema_migration` (upgrades that were run) and
`part_words` (the full-text index of the catalogue page).

## 2. From one table to third normal form

The data starts as one CSV row, for example this one from the practice catalogue
(`data/catalogue/shop_catalogue.csv`, an invented shop):

| part_number | category | brand | fits |
|---|---|---|---|
| 55063-13DKW | OIL FILTER | Minaki | Toyota Prius 2010-2012; Honda Civic 2014-2020 |

| Step | Rule | What was wrong | What we did |
|---|---|---|---|
| **1NF** | One value in each field, no lists | `fits` holds a list of cars, and each car is three facts (make, model, years) | One row for each car in `part_fitment` |
| **2NF** | Every value depends on the whole key | In (part, car, year) the make and the model depend only on the car | `vehicle` holds make and model once; `part_fitment` keeps only its number |
| **3NF** | No value depends on another value that is not the key | The display name depends on the part type, not on the part; the brand and the source are names that repeat | `part_type`, `brand`, `data_source` are own tables |

Every table was checked in the same way. Three things look like repeated facts, but are not:

- `part.number_key` is made from `part_number` by the program. It is saved because the database must refuse two spellings
  of one number (`PH-4967` and `PH 4967`), and only a saved column can have a UNIQUE rule.
- `search.threshold` is the limit at the moment of that search. The limit of today may be another one.
- `part_words` is an index, like any other index. Triggers keep it in step.

## 3. Rules that the database checks itself

A program can have a mistake, so the database refuses wrong data on its own:

- **Links**: every foreign key is checked; deleting a search deletes its lines; a part type that is used cannot be deleted.
- **Values**: a price or a stock cannot be negative, a rating is 0 to 5, a year is 1900 to 2100 and “from” is not after
  “to”, a role is `staff` or `admin`, a closed review has a time.
- **Unique**: one part number (in any spelling), one user name, one photo, one open alert for each rule.
- **All or nothing**: each request writes in one transaction.

`tests/web/test_database.py` tries to break each of these rules.

## 4. Speed

Measured on the project laptop with **100,000 parts** (`code/scripts/25_speed_test.py --many-parts`, 22.12.2026):

| What | 95% take at most |
|---|---|
| Catalogue: first page / page 400 / one type | 0.014 s / 0.013 s / 0.010 s |
| Catalogue: words / start of a number | 0.024 s / 0.012 s |
| Page of one part | 0.006 s |
| Search for a part number / for a number with one mistake | 0.033 s / 0.066 s |
| Search for the numbers of a label with 38 lines | 0.43 s |
| Save one change | 0.003 s |
| Bring in 100,000 parts from a CSV file, once | 13 s |
| Backup with check / put back with check, once | 2.3 s / 2.5 s |

These indexes make it fast:


| Index | Makes this fast |
|---|---|
| `part (is_active, rating_count DESC)` | The catalogue page, most popular parts first |
| `part (part_type_id, is_active, rating_count DESC)` | One part type; the parts under an answer |
| `part (number_key)`, unique | A part number; it also refuses the same number twice |
| `part_words`, full text (FTS5) | Words in the name, the number and the description |
| `part (brand_id)`, `part_fitment (vehicle_id, year_from, year_to)` | One brand; the parts for one car |
| `search (created_at)`, `audit_log (created_at)`, `review_task (status, created_at)` | Dashboard, record of changes, open reviews |

A few of the longer questions the system asks:

```sql
-- the catalogue page: words or the start of a number, one type, one brand, the most popular parts first.
-- It finds the few hits first, then reads the details of only the 24 parts of this page.
SELECT p.part_id
FROM (SELECT rowid AS part_id FROM part_words WHERE part_words MATCH ?
      UNION
      SELECT part_id FROM part WHERE LENGTH(?) >= 3 AND number_key >= ? AND number_key < ? || '~') hit
CROSS JOIN part p USING (part_id)
WHERE p.is_active = 1
  AND p.part_type_id = (SELECT part_type_id FROM part_type WHERE code = ?)
  AND p.brand_id = (SELECT brand_id FROM brand WHERE name = ?)
ORDER BY p.rating_count DESC, p.part_id LIMIT ? OFFSET ?;

-- the dashboard: answers and what the customers said about them
SELECT COUNT(*) AS n, SUM(status = 'MATCH') AS matched, SUM(kind = 'photo') AS photos, AVG(duration_ms) AS mean_ms,
       SUM(f.is_right = 1) AS said_right, SUM(f.is_right = 0) AS said_wrong
FROM search s LEFT JOIN feedback f USING (search_id) WHERE s.created_at >= ?;
```

## 5. People working at the same time

SQLite is in WAL mode: customers read while a staff member saves. A search reads one state of the data from start to end.
Two writers wait for each other for up to 10 seconds; one write takes about 3 milliseconds.

## 6. Upgrades

`webapp/backend/migrations/` holds numbered SQL files. At every start the program runs the files this database has not seen yet.
Each file is one transaction: a broken upgrade changes nothing. A release makes a backup first
([OPERATIONS.md](OPERATIONS.md)).

| File | What it adds |
|---|---|
| `001_schema.sql` | All tables, rules, indexes and counters |
| `002_catalogue_word_index.sql` | Full-text index for the catalogue page |
| `003_photo_tips.sql` | Advice after a “No match” photo is saved with the search |
| `004_popular_parts_index.sql` | Index for the first pages of a big catalogue |
| `005_part_photo_vector.sql` | The catalogue photo of each part as a vector: the most similar parts come first |
| `006_photo_steps.sql` | For each photo search: the part that YOLOv8 found, with its box, and the part type that the words on the label mean |

## 7. Backup and recovery

- **When**: every day by itself, before each release, and by button on the system page. The newest 14 copies are kept.
- **How**: SQLite's own online backup, so nobody has to stop working. Each copy is opened and checked at once
  (`integrity_check`, `foreign_key_check`).
- **Put back**: `python -m backend.manage restore --env prod`. A damaged or foreign file is refused. The present database
  is kept as `parts.before_restore`.

**Tried for real** on 22.12.2026: the database of UAT was taken away while the system was off. The backup (1,892 parts)
was back after 0.3 s, and the system with all models was ready 10 s after that. The 19 searches made after the backup were lost, all
parts were there. The goal is 5 minutes and at most 24 hours of lost data. With 100,000 parts, putting the backup back takes
2.5 s.
