-- Two steps of a photo search that the answer page explains.
--
-- 1. The part that YOLOv8 found in the photo. The page shows the box, so the customer sees which part
-- was searched. The place is relative (0 to 1): it fits the small copy of the photo in the browser too.
CREATE TABLE search_found_part (
    search_id     TEXT PRIMARY KEY REFERENCES search (search_id) ON DELETE CASCADE,
    part_type_id  INTEGER NOT NULL REFERENCES part_type (part_type_id),
    confidence    REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    x             REAL NOT NULL CHECK (x BETWEEN 0 AND 1),
    y             REAL NOT NULL CHECK (y BETWEEN 0 AND 1),
    width         REAL NOT NULL CHECK (width > 0 AND width <= 1),
    height        REAL NOT NULL CHECK (height > 0 AND height <= 1),
    is_used       INTEGER NOT NULL CHECK (is_used IN (0, 1))     -- 1: searched with this cut-out, 0: whole photo
) WITHOUT ROWID;

-- 2. The part type that the words on the label mean (BGE-M3), and how similar its closest catalogue text is.
ALTER TABLE search ADD COLUMN label_type_id INTEGER REFERENCES part_type (part_type_id);
ALTER TABLE search ADD COLUMN label_score REAL;
