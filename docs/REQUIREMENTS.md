# Functional Requirements: Car Part Finder

| | |
|---|---|
| Project | Data Analysis and Machine Learning for Car Part Retrieval (web app: Car Part Finder) |
| Authors | Group 7: Tith Annchhengly, Ty Kimhong, Thypheap Sachakponleupragna, Leang Serminh |
| Supervisor | Mr. Chap Chanpiseth |
| Date | 23 December 2026 |
| Version | 1.1 |

### Version history

| Version | Approved by | Revision date | Description of change | Author |
|---|---|---|---|---|
| 1.0 | *(to be signed)* | 22.12.2026 | First full version: web app, database, staff functions | Group 7 |
| 1.1 | *(to be signed)* | 23.12.2026 | One workflow for every photo: FR-01, FR-02, FR-03 and FR-08 ([CHANGELOG.md](CHANGELOG.md), C8) | Group 7 |

### Authorization memorandum

I have carefully assessed the Functional Requirements Document for **Car Part Finder**.

- ☐ The document is accepted.
- ☐ The document is accepted pending the changes noted.
- ☐ The document is not accepted.

| Name | Role | Signature | Date |
|---|---|---|---|
| Mr. Chap Chanpiseth | Supervisor | | |
| | Project manager (Group 7) | | |

## 1. Introduction

### 1.1 Purpose

This document says what Car Part Finder must do, for whom, and how each point is checked. The team builds and tests
against it; the supervisor can compare the finished system with it. The qualities of the system (speed, security ...)
are in [NONFUNCTIONAL_REQUIREMENTS.md](NONFUNCTIONAL_REQUIREMENTS.md). The proof that each requirement is built and
tested is in [TRACEABILITY.md](TRACEABILITY.md).

## 2. Business requirements overview

A customer comes to a car part shop with an old part in the hand, a photo, a number on a torn label, or only a word.
Finding the right part takes long, and a wrong part costs money and trust. The system must:

| Business need | What the system gives |
|---|---|
| **B1** Find the right part fast, from whatever the customer has | Search by photo, label, part number and name (FR-01 to FR-06) |
| **B2** Never sell a wrong part because of a guess | “No match”, “Probably” and “Did you mean”, each answer is explained (FR-05, FR-07, FR-08) |
| **B3** Show what the shop has | Catalogue with price, stock and cars (FR-09, FR-10) |
| **B4** The shop keeps the data right without a programmer | Forms, CSV files, own photos without training (FR-14 to FR-16) |
| **B5** The shop learns from mistakes | Feedback, list of doubtful answers, dashboard (FR-11, FR-12, FR-17) |
| **B6** The system can be trusted every day | Accounts, record of changes, alerts, backups (FR-13, FR-18, FR-19, FR-21, FR-22) |

**Users.** *Customer*: uses a phone, needs no account. *Staff*: signs in, looks after parts and photos, checks doubtful
answers. *Admin*: staff who also looks after accounts and backups. *Developer*: connects other programs.

### 2.1 Assumptions and constraints

- We found no partner shop in Phnom Penh. The catalogue is real public data: 1,892 listings from Amazon.com
  ([REAL_DATA.md](REAL_DATA.md)). A shop can replace it with its own CSV file.
- The photo model knows 50 part types. It gives the type and puts the most similar parts first; the exact part needs its number.
- YOLOv8 can find 4 of these types in a photo of a whole car: headlights, taillights, side mirrors and wheels.
- Search texts are English or French. Khmer text is out of scope (decided 15.12.2026).
- Nothing is sold in the app. It finds parts; the shop sells them.

## 3. Functional requirements and user impacts

**Must** = the system is not useful without it. **Should** = important, but there is another way.
**Could** = nice to have.

<!-- table:start -->
| ID | Requirement | Priority | User |
|---|---|---|---|
| FR-01 | **Search by photo.** The customer sends one photo (JPG, PNG or WebP, up to 10 MB) and gets the part type with matching parts, the most similar ones first, or “No match”. | Must | Customer |
| FR-02 | **Find the part in the photo.** When other things are in the photo, the system finds a light, a mirror or a wheel by itself and shows the box. The customer can also draw a box around the part, with a finger, a mouse or the keyboard. | Should | Customer |
| FR-03 | **Read the label.** The system reads the text on the photo. A part number of the catalogue in that text decides the answer before the look of the part. The meaning of the other words helps when the look alone is not enough. | Must | Customer |
| FR-04 | **Search by part number.** The customer types a part number. Spaces, dashes, capital letters and look-alikes (O and 0, I and 1, S and 5, B and 8) do not matter. | Must | Customer |
| FR-05 | **Show similar numbers.** When no number is exactly the same, the system shows the closest numbers as “Did you mean” or as a hint, never as a sure answer. | Should | Customer |
| FR-06 | **Search by name or meaning.** The customer types the name of a part in English or French, or describes it in own words. | Must | Customer |
| FR-07 | **Say “No match” and help.** When nothing in the catalogue is similar enough, the system says “No match” and gives advice for a better photo or text. An answer that is only likely is marked “Probably”, with the request to compare. A guess is never shown as a sure answer. | Must | Customer |
| FR-08 | **Explain the answer.** Each answer shows why: the part that was found in the photo, the text that was read, the most similar part types, their similarity and the limit. | Should | Customer |
| FR-09 | **Show the part details.** Each part has a page with number, name, brand, price, stock, the cars it fits and a photo. | Must | Customer |
| FR-10 | **Browse the catalogue.** The customer can look through all parts, by type, brand, words or the start of a number. | Should | Customer |
| FR-11 | **Give feedback.** The customer can say if the answer was right or wrong and write a comment. | Should | Customer |
| FR-12 | **Check doubtful answers.** Answers that a customer called wrong, or where label and photo disagree, go to a list for the staff. The staff closes them with a note. | Should | Staff |
| FR-13 | **Sign in with a role.** Staff pages need a user name and a password. There are two roles: staff and admin. | Must | Staff |
| FR-14 | **Add, change and hide parts.** The staff can add a part, change it and hide it. A change is found by the search at once. | Must | Staff |
| FR-15 | **CSV files in and out.** The staff can bring in many parts from a CSV file. The file is checked first and every mistake is shown with its line. The catalogue can be saved as CSV. | Must | Staff |
| FR-16 | **Add shop photos without training.** The staff can add own photos of a part type. The photo search uses them at once; no training is needed. An own photo decides only when it is very similar to the photo of the customer. | Should | Staff |
| FR-17 | **Dashboard.** The staff sees how many searches there were, how many got an answer, what customers said, and which parts were asked for. | Should | Staff |
| FR-18 | **Manage accounts.** The admin can add accounts, set a new password and switch an account off. The last admin cannot be switched off. | Must | Admin |
| FR-19 | **Record of changes.** Every change of parts, photos, accounts and reviews is written down with time and user. | Should | Admin |
| FR-20 | **JSON API.** Other programs can use the same search and catalogue as JSON. | Could | Developer |
| FR-21 | **Health, numbers and alerts.** The system checks itself every 15 seconds and shows an alert to the staff when something is wrong. The alert closes when the problem is over. | Should | Admin |
| FR-22 | **Backup and recovery.** The database is saved every day and by button. Each copy is checked. A copy can be put back with one command. | Must | Admin |
<!-- table:end -->

### 3.1 Usability

- The first page has only two choices: a photo, or words. A customer needs no explanation and no account.
- Every answer says in the first line how sure it is: *Exact part number*, *Did you mean this one?*, *Looks like*,
  *Probably*, *No match*.
- Mistakes are explained next to the form, and nothing that was typed is lost.
- Measured by NFR-04 (phones, SUS) and NFR-05 (accessibility).

### 3.2 Performance

A photo search with label reading takes at most 10 s, a text search at most 2 s (NFR-01), also with 100,000 parts
(NFR-03).

### 3.3 Supportability

- One laptop or shop computer is enough; no graphics card and no internet are needed (NFR-10).
- [USER_GUIDE.md](USER_GUIDE.md) is for customers and staff, [OPERATIONS.md](OPERATIONS.md) for the person who runs it.
- A new staff member needs about 15 minutes with the user guide.

### 3.4 Security

Staff pages need an account; accounts have roles; each change is recorded (FR-13, FR-18, FR-19). Details: NFR-06, NFR-07.

### 3.5 Interface

- **People**: web pages, phone first. The menu is the same on every page; the part you are on is marked.
- **Programs**: JSON API under `/api/v1`, described in `/api/openapi.json` (FR-20).
- **Files**: CSV in UTF-8, the same columns in and out ([SHOP_CATALOGUE.md](SHOP_CATALOGUE.md)).

### 3.6 Assumptions and constraints

- One computer runs the system for one shop. SQLite is fast enough for that ([DATABASE.md](DATABASE.md)).
- The first start loads the AI models and takes about a minute.

## 4. Compliance requirements

- **Photos of customers** are kept only when they agree, without place data (NFR-07).
- **Data sources.** Catalogue and test photos come from the public dataset Amazon Reviews 2023. It is used for study only:
  photos of customers are not published, not in the repository and not in the report.
- **Licences.** All libraries are open source. Fonts (Inter, Space Grotesk) are under the SIL Open Font License; their
  licence files are in `webapp/backend/static/fonts`.

### 4.1 Assumptions and constraints

Before a real shop uses the system, it must use its own catalogue and photos instead of the study data.

## Appendix A: References

| Document | Description | Location |
|---|---|---|
| Non-functional requirements | Qualities and how they are measured | [NONFUNCTIONAL_REQUIREMENTS.md](NONFUNCTIONAL_REQUIREMENTS.md) |
| Traceability table | Requirement → code → tests → result | [TRACEABILITY.md](TRACEABILITY.md) |
| Architecture | Parts of the system, flow charts, patterns, failure cases | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Database | Diagram, normalisation, speed, backup test | [DATABASE.md](DATABASE.md) |
| Results | All measurements of the AI part | [RESULTS.md](RESULTS.md) |
| Changes | What changed, why, and who agreed | [CHANGELOG.md](CHANGELOG.md) |
| Real data | Where the catalogue, the photos and the search texts come from | [REAL_DATA.md](REAL_DATA.md) |
| Shop catalogue | The columns of the CSV file | [SHOP_CATALOGUE.md](SHOP_CATALOGUE.md) |
| User guide | For customers and staff | [USER_GUIDE.md](USER_GUIDE.md) |
| Operations | For the person who runs the system | [OPERATIONS.md](OPERATIONS.md) |

## Appendix B: Key terms

| Term | Meaning |
|---|---|
| Catalogue | The list of parts the shop has |
| Part type | A kind of part, for example *oil filter* (50 types) |
| Part number | The code of the maker for exactly one part, for example *PH4967* |
| Embedding / vector | A list of numbers that describes a photo or a text; similar things have similar vectors |
| Similarity | How close two vectors are, up to 1.00 |
| Limit (threshold) | The similarity an answer needs; below it the answer is “No match” |
| No match | The honest answer when the system is not sure or the shop does not have the part |
| FAR | False accept rate: how often a part that the shop does NOT have still gets an answer |
| OCR | Reading text in a photo |
| UAT | User acceptance test: the system where users try a new version before it goes live |
