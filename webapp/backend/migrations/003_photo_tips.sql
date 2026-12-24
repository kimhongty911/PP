-- Advice for the customer after a No Match photo ("the photo is dark: add light").
CREATE TABLE search_tip (
    search_id  TEXT NOT NULL REFERENCES search (search_id) ON DELETE CASCADE,
    tip_no     INTEGER NOT NULL CHECK (tip_no >= 1),
    text       TEXT NOT NULL,
    PRIMARY KEY (search_id, tip_no)
) WITHOUT ROWID;
