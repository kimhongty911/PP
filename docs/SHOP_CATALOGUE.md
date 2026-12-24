# Shop catalogue (SYNTHETIC)

We have no partner shop, so `data/catalogue/shop_catalogue.csv` is **made up** by
`code/scripts/16_make_shop_catalogue.py` (fixed seed, same file every run). Every row says so in
`data_source`. Replace it with a real shop's file with the same columns; nothing else changes.

## What is in it

200 parts: 4 for each of our 50 part types, 12 invented brands. Each row:

| Column | Example | Rule |
|---|---|---|
| `product_id` | P0001 | unique, P0001 to P0200 |
| `part_number` | 03850-TSW-E08 | unique, also after OCR look-alike folding (O/0, I/1, S/5, B/8) |
| `category` | AIR COMPRESSOR | exactly one of the 50 image classes |
| `name` | Remanufactured A/C Compressor | unique |
| `brand` | Nakaro | invented; each brand uses one number style |
| `fits` | Kia Sorento 2019-2023; Mazda CX-5 2016-2022 | 1-3 real car models, random years (made up) |
| `price_usd` | 285.99 | inside a set range per part type; brand tier sets low / middle / high |
| `stock_quantity` | 3 | 0-500; cheap parts have more stock; about 8% out of stock |
| `rating` | 4.1 | 1.0-5.0, one decimal; higher for premium brands |
| `description` | Premium A/C compressor that pumps refrigerant ... | one sentence |
| `created_at` | 2025-10-16 | 2024-01-01 to 2026-12-14, ISO format |
| `data_source` | synthetic (Group 7 demo, not a real shop) | same on every row |

## Why it is built this way

- **Linked to the image model.** `category` uses the 50 class names, so the photo route
  (part type) and the label route (part number) can check each other.
- **Linked to the label test.** The 200 part numbers are the made-up numbers of the simulated
  label test (step 15), in 4 real-world styles: `90915-YZZD2`, `0 986 424 720` (printed with
  spaces), `BKR6EIX`, `15400-PLM-A02`. So those label photos are found in this catalogue.
- **Look-alike parts, different numbers.** 4 parts per type look alike in a photo; only the
  label tells them apart. This is the problem the hybrid rule solves.
- **Checked by code.** The script refuses to write the file if a rule above breaks;
  `tests/test_shop_catalogue.py` checks it again.

## Text queries for the typed-search test

`data/catalogue/typed_queries.csv` holds 200 queries that WE wrote (not real customers): for each
of the 50 part types an English name ("brake disc"), an English description ("round metal disc
that the pads squeeze"), a French name ("disque de frein") and a French description. They are
worded differently from the catalogue on purpose: no query copies a catalogue description.
`code/scripts/17_typed_search_test.py` adds 400 part-number queries made from this catalogue (as
printed, and with one slip) and measures the typed search (`code/car_part_retrieval/typed_search.py`).

## Limits

Prices, stock, ratings, fits and dates are made up. Price ranges are rough guesses, not market
data. Do not use this file to price or sell real parts.
