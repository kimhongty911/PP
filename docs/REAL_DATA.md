# Real data (steps 19-24)

We found no partner shop in Phnom Penh. So, to test with real data instead of made-up data, we use
public data from a real shop: Amazon.com. This file says what the data is, how we turned it
into a catalogue and test sets, what we checked by eye, and what it cannot show.

Results: [RESULTS.md](RESULTS.md), sections 7, 8, 10 and 11.

## Sources

| Data | What we use | Size | Terms |
|---|---|---|---|
| **Amazon Reviews 2023**, Automotive product listings (McAuley Lab, UC San Diego) | title, brand, price, star rating, number of ratings, Amazon category path, "details" (Manufacturer Part Number), link to the main photo | 2,003,129 listings (`meta_Automotive.jsonl`, 5.35 GB) | The dataset card states no licence (checked 15 Dec 2026). We cite the paper and do not share the raw file (`data/raw/` is git-ignored). |
| **Shopping Queries Dataset** (ESCI), Amazon Science | real customer searches; for each search, people labelled up to 40 products as Exact / Substitute / Complement / Irrelevant | 130,652 searches, 2,621,288 labels (English, Spanish, Japanese) | Apache-2.0 (licence file in `data/raw/esci/LICENSE`) |
| **Product photos** | the main photo of each listing in our real catalogue, from the photo link in the listing | 1,892 photos | Amazon listing photos. Used only to test; not shared (`data/raw/` is git-ignored). |
| **Photos of real customers** (Amazon Reviews 2023, reviews of Automotive products) | photo links in the reviews of the listings of our catalogue | 11,521 links, 3,349 photos downloaded, 1,992 used | Belong to the customers who took them. Used for this study only: not in git, not shown in the report or the slides. |

Citations:
- Hou, Y., Li, J., He, Z., Yan, A., Chen, X., McAuley, J. (2024). *Bridging Language and Items
  for Retrieval and Recommendation.* arXiv:2403.03952.
- Reddy, C. K., et al. (2022). *Shopping Queries Dataset: A Large-Scale ESCI Benchmark for
  Improving Product Search.* arXiv:2206.06588.

Run `python scripts/19_get_real_data.py` once (in the folder `code/`): it downloads the files (about 6.5 GB) and writes
everything below.

## Which part type? Word rules, fixed before testing

[code/car_part_retrieval/part_types.py](../code/car_part_retrieval/part_types.py) decides which of our 50
part types a product title or a search is about. For each type it has words that must appear
("brake pads") and words that must not ("brake pad spreader", "wear sensor"). Words that mean
"not a car part" block every type: toys, tools, tester, cleaner, charger, bike, motorcycle,
mower, boat, home items, manuals and more. We wrote and fixed the rules by reading samples of
the data, before any model was run on it (the eye check below).
[tests/test_real_data.py](../tests/test_real_data.py) checks them with real titles, including
the mistakes the eye checks found.

## 1. Real shop catalogue: `data/catalogue/real_shop_catalogue.csv`

A listing goes into the catalogue when all of these are true:
1. its title names exactly one of our 50 part types (the word rules);
2. Amazon's own category path agrees (for example a brake pad must be under "Brake System >
   Brake Pads"), and it is not a motorcycle part;
3. it has a Manufacturer Part Number (5-24 letters and digits after cleaning, at least one
   digit; not an Amazon id, not a spec line with ":", not a word like "Spoiler1", not a list of
   years) and a main photo.

Then one listing per part number (the one with the most ratings), and per part type the 40
listings with the most ratings (popular parts = what a shop is likely to stock).

**Result.** 151,810 of the 2,003,129 listings pass the three rules (144,811 after one listing
per part number). The catalogue keeps 1,892 of them: 40 for each of 47 types, 11 engine blocks
and 1 car radio. No transmission passed the rules. 1,597 rows (84%) have a price (median
US$62.51, from US$2.99 to US$3,146.71); 436 brands; median 261 ratings per listing.

Real car radios are rare here because Amazon files them under Electronics, not Automotive (the
file we use). Most "radios" in the Automotive file were dash kits that hold a radio, so the
rules now need a device word (stereo, receiver, Bluetooth ...) too.

**Eye check.** We read random catalogue rows by eye and fixed the rules three times, before any
model was run on this data. The mistakes were pieces sold alone (pulleys, brackets, covers,
seals, sensors), parts for other vehicles (golf carts, ATVs, lawn tractors, forklifts) and radio
dash kits. Then we froze the rules and read a NEW random sample (5 rows per type,
`outputs/real_data/eye_check_final_sample.csv`, our verdict on every row):

| Check | Rows read | Clearly wrong | Doubtful | Used to change the rules |
|---|---|---|---|---|
| 1 (first rules) | 147 | about 19 (13%) | - | yes |
| 2 | 245 | 17 (6.9%) | 3 | yes |
| 3 | 241 | 13 (5.4%) | 4 | yes |
| **Final, new sample** | 241 | **8 (3.3%)** | 4 (1.7%) | no |

So about 3-5% of the catalogue rows are not the part type they are filed under (for example an
A/C compressor belt filed as a compressor, a crankshaft sensor as a crankshaft). The tests
below count such a row's type as the truth, so a few "right" and "wrong" answers are really
the other way round.

Columns are the same as in the synthetic catalogue, plus `n_ratings`, `amazon_category` and
`image_url`. Prices are Amazon prices in US dollars when the data was collected (2023);
`stock_quantity` is empty because Amazon gives no stock counts. The app
(`find_car_part.py`) uses this catalogue when it exists.

## 2. Real customer searches: `data/catalogue/real_queries.csv`

From the English and Spanish searches we keep two kinds. The "Exact" labels were given by
people (Amazon's annotators); the part type of each Exact product comes from our word rules.
- **in_stock**: the search asks for one of our part types. Either the search names the type and
  at least half of its Exact products are that type, or it names no type (for example a part
  number like "dg-508"), names nothing else, and at least 80% of 3 or more Exact products are
  that type. Right answer: a part of that type.
- **not_stock**: the search mentions one of our part words but asks for something else ("oil
  filter wrench", "car battery charger", "nest thermostat"). Right answer: No Match.

Everything unclear is left out.

**Result.** 111 in-stock searches (105 English, 6 Spanish) for 29 of our part types, and 671
not-in-stock searches (665 English, 6 Spanish). 89 of the 111 in-stock searches name the part
type ("mazda 3 headlights"); the others are part numbers ("dg-508") or other words ("8x6.5
dually wheels"). Most not-in-stock searches mention a battery (419 of 671: phone, AA, drone,
laptop batteries), then a starter (51: "jump starter", "guitar starter kit"), a headlight (44:
LED bulbs) and a carb (36: "low carb"). We read all 111 in-stock searches and 60 random
not-in-stock ones by eye and found no wrong label.

## 3. Real product photos (step 21)

The main photo of each catalogue listing: the part on a white background, often with its box,
sometimes with the part number printed on it. Step 21 shrinks each photo to at most 1024 px
(about a phone photo) and reads it with PaddleOCR. A photo whose CLIP vector is 0.97 or more
similar to a Kaggle photo is a near-copy (the same picture is in the Kaggle set) and is
reported apart.

Result (`outputs/real_label/summary.csv`, RESULTS.md section 8; 1,887 photos without the 5
near-copies): OCR reads some text on 47% of the photos, but the listing's own part number on only
3.8%. The hybrid gives the exact listing for 4.4% of in-stock photos (image only: 0%), the right
part type without a number for 41%, a wrong answer for 1.4% (image only: 1.2%) and No Match for
53%. FAR on photos of hidden parts: 6.4%. The extra wrong answers come from 5 listings whose
photo shows another listing's real number (kits, a near-same model).

## 4. Phone photos and labels of real customers (steps 23 and 24)

They replace the photos from a partner shop. Customers photographed the part they received: in the hand, on the floor, in
the box, in the car. Each photo belongs to a review of one listing of our catalogue, so its part type and its part number
are known.

- **How we got them.** `code/scripts/23_get_label_photos.py` reads the review file (8.73 GB) from the internet block by block
  and keeps only the photo links of our 1,892 parts: 11,521 photos of 1,105 listings in 48 part types, from 2010 to 2023.
  We stopped after 215 of the 261 blocks (82%), because the connection became too slow. The file is not sorted by part,
  so the missing rest does not prefer some parts.
- **Private.** No user name, user id or review text is kept. Some photos show people, number plates or an address, so
  the photos stay on our computer. Delete `data/raw/label_photos/` when the study is over.
- **What we use.** At most 2 photos of each listing, picked at random: 1,992 photos of 1,102 listings, split by listing
  into a tuning half (998) and a test half (994).
- **What they show.** We looked at all 1,051 photos on which the reader found text, and at 96 others: 235 show a label, a
  box or a number, and 96 show the own part number so that a person can read it. In a random sample of 240 test photos,
  the part itself was clearly visible on 102 (42.5%). The others show a whole car, an engine, a box or a detail.
- **Marks.** `data/catalogue/label_photo_marks.csv` and `part_photo_marks.csv` hold the marks. They were made by the AI
  assistant of this project, by eye and without the answers of the system. A team member should check a sample.

Results: [RESULTS.md](RESULTS.md), sections 9 and 11.

## Limits

- **Amazon US, not a Phnom Penh shop.** Real listings, but a US online shop: other brands,
  other cars, English titles.
- **Prices from 2023, in US dollars; no stock counts.**
- **Customer photos, not shop photos.** Most of them show new parts. Old, dirty parts and worn labels are rare.
- **Searches from 2022; few Spanish ones; no French or Khmer.** Only 6 + 6 Spanish searches, too few for a result of their own. Real French searches
  do not exist in this dataset, so French stays simulated (step 17).
- **Labels come from rules + human Exact labels.** We read samples by eye, but some labels can
  still be wrong.
- **Not every part type is covered** (see the counts above).
