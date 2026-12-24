-- Car Part Finder database, version 1. Third normal form: every fact is stored once.
-- Diagram, reasons and the step-by-step normalisation: docs/DATABASE.md

-- ---------------------------------------------------------------- the shop catalogue
CREATE TABLE part_type (
    part_type_id  INTEGER PRIMARY KEY,
    code          TEXT NOT NULL UNIQUE CHECK (code = UPPER(code) AND LENGTH(code) >= 2),  -- class name of the image model
    display_name  TEXT NOT NULL
);

-- Other names of a part type ("brake pads", "plaquettes de frein"): typed search looks here first.
CREATE TABLE part_type_name (
    name_key      TEXT PRIMARY KEY CHECK (LENGTH(name_key) >= 2),   -- lower case, no accents
    name          TEXT NOT NULL,
    language      TEXT NOT NULL CHECK (language IN ('en', 'fr')),
    part_type_id  INTEGER NOT NULL REFERENCES part_type (part_type_id) ON DELETE CASCADE
);

CREATE TABLE brand (
    brand_id  INTEGER PRIMARY KEY,
    name      TEXT NOT NULL UNIQUE COLLATE NOCASE CHECK (LENGTH(TRIM(name)) > 0)
);

CREATE TABLE data_source (
    source_id  INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE
);

CREATE TABLE part (
    part_id         INTEGER PRIMARY KEY,
    part_number     TEXT NOT NULL CHECK (LENGTH(TRIM(part_number)) >= 1),
    number_key      TEXT NOT NULL UNIQUE CHECK (LENGTH(number_key) >= 3),  -- no spaces or dashes, O=0 I=1 S=5 B=8
    part_type_id    INTEGER NOT NULL REFERENCES part_type (part_type_id),
    brand_id        INTEGER REFERENCES brand (brand_id),
    source_id       INTEGER REFERENCES data_source (source_id),
    external_id     TEXT UNIQUE,                                            -- id of the listing in the source
    name            TEXT NOT NULL CHECK (LENGTH(TRIM(name)) > 0),
    description     TEXT NOT NULL DEFAULT '',
    fit_note        TEXT NOT NULL DEFAULT '',                               -- "fits" text that names no exact car
    price_usd       REAL CHECK (price_usd IS NULL OR price_usd >= 0),
    stock_quantity  INTEGER CHECK (stock_quantity IS NULL OR stock_quantity >= 0),  -- NULL = not known
    rating          REAL CHECK (rating IS NULL OR rating BETWEEN 0 AND 5),
    rating_count    INTEGER NOT NULL DEFAULT 0 CHECK (rating_count >= 0),
    is_active       INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE INDEX ix_part_type_popular ON part (part_type_id, is_active, rating_count DESC);
CREATE INDEX ix_part_brand ON part (brand_id);

CREATE TABLE vehicle (
    vehicle_id  INTEGER PRIMARY KEY,
    make        TEXT NOT NULL COLLATE NOCASE,
    model       TEXT NOT NULL COLLATE NOCASE,
    UNIQUE (make, model)
);

CREATE TABLE part_fitment (
    part_id     INTEGER NOT NULL REFERENCES part (part_id) ON DELETE CASCADE,
    vehicle_id  INTEGER NOT NULL REFERENCES vehicle (vehicle_id),
    year_from   INTEGER NOT NULL CHECK (year_from BETWEEN 1900 AND 2100),
    year_to     INTEGER NOT NULL CHECK (year_to BETWEEN 1900 AND 2100),
    PRIMARY KEY (part_id, vehicle_id, year_from),
    CHECK (year_from <= year_to)
) WITHOUT ROWID;
CREATE INDEX ix_fitment_vehicle ON part_fitment (vehicle_id, year_from, year_to);

-- ---------------------------------------------------------------- people
CREATE TABLE app_user (
    user_id        INTEGER PRIMARY KEY,
    username       TEXT NOT NULL UNIQUE COLLATE NOCASE CHECK (LENGTH(username) BETWEEN 3 AND 40),
    password_hash  TEXT NOT NULL,
    role           TEXT NOT NULL CHECK (role IN ('staff', 'admin')),
    is_active      INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at     TEXT NOT NULL
);

CREATE TABLE user_session (
    token_hash  TEXT PRIMARY KEY,                    -- SHA-256 of the cookie, never the cookie itself
    user_id     INTEGER NOT NULL REFERENCES app_user (user_id) ON DELETE CASCADE,
    csrf_token  TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    expires_at  TEXT NOT NULL
) WITHOUT ROWID;
CREATE INDEX ix_session_user ON user_session (user_id);

-- ---------------------------------------------------------------- what the models need
-- Photos the shop took of its own parts. The vector is plain CLIP (before the adapter).
CREATE TABLE gallery_photo (
    photo_id      INTEGER PRIMARY KEY,
    part_type_id  INTEGER NOT NULL REFERENCES part_type (part_type_id),
    file_name     TEXT NOT NULL UNIQUE,
    sha256        TEXT NOT NULL UNIQUE,
    clip_tag      TEXT NOT NULL,
    embedding     BLOB NOT NULL,
    added_by      INTEGER REFERENCES app_user (user_id) ON DELETE SET NULL,
    added_at      TEXT NOT NULL
);
CREATE INDEX ix_gallery_type ON gallery_photo (part_type_id);

CREATE TABLE part_vector (                           -- vector of the meaning of a catalogue row
    part_id    INTEGER PRIMARY KEY REFERENCES part (part_id) ON DELETE CASCADE,
    model      TEXT NOT NULL,                        -- vectors of two models must never be compared
    text_sha1  TEXT NOT NULL,                        -- of the text it was made from: tells when it is old
    vector     BLOB NOT NULL
);

-- ---------------------------------------------------------------- searches and what people say about them
CREATE TABLE search (
    search_id      TEXT PRIMARY KEY,
    kind           TEXT NOT NULL CHECK (kind IN ('photo', 'text')),
    query_text     TEXT NOT NULL DEFAULT '',
    photo_file     TEXT,                             -- only when the customer agreed to keep the photo
    status         TEXT NOT NULL CHECK (status IN ('MATCH', 'NO MATCH')),
    route          TEXT NOT NULL,
    message        TEXT NOT NULL,
    score          REAL,
    threshold      REAL,
    part_type_id   INTEGER REFERENCES part_type (part_type_id),
    needs_check    INTEGER NOT NULL DEFAULT 0 CHECK (needs_check IN (0, 1)),
    model_version  TEXT NOT NULL,
    duration_ms    INTEGER NOT NULL CHECK (duration_ms >= 0),
    created_at     TEXT NOT NULL,
    CHECK (kind = 'photo' OR LENGTH(query_text) > 0)
) WITHOUT ROWID;
CREATE INDEX ix_search_time ON search (created_at);

CREATE TABLE search_candidate (                      -- the most similar part types, best first
    search_id     TEXT NOT NULL REFERENCES search (search_id) ON DELETE CASCADE,
    rank          INTEGER NOT NULL CHECK (rank >= 1),
    part_type_id  INTEGER NOT NULL REFERENCES part_type (part_type_id),
    score         REAL NOT NULL,
    PRIMARY KEY (search_id, rank)
) WITHOUT ROWID;

CREATE TABLE search_part (                           -- the catalogue parts shown as the answer or as a hint
    search_id  TEXT NOT NULL REFERENCES search (search_id) ON DELETE CASCADE,
    rank       INTEGER NOT NULL CHECK (rank >= 1),
    part_id    INTEGER NOT NULL REFERENCES part (part_id) ON DELETE CASCADE,
    is_hint    INTEGER NOT NULL DEFAULT 0 CHECK (is_hint IN (0, 1)),
    PRIMARY KEY (search_id, rank)
) WITHOUT ROWID;
CREATE INDEX ix_search_part_part ON search_part (part_id);

CREATE TABLE search_label_line (                     -- what was read on the label
    search_id   TEXT NOT NULL REFERENCES search (search_id) ON DELETE CASCADE,
    line_no     INTEGER NOT NULL CHECK (line_no >= 1),
    text        TEXT NOT NULL,
    confidence  REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    PRIMARY KEY (search_id, line_no)
) WITHOUT ROWID;

CREATE TABLE feedback (                              -- one answer per search: was it right?
    search_id   TEXT PRIMARY KEY REFERENCES search (search_id) ON DELETE CASCADE,
    is_right    INTEGER NOT NULL CHECK (is_right IN (0, 1)),
    comment     TEXT NOT NULL DEFAULT '' CHECK (LENGTH(comment) <= 500),
    created_at  TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE review_task (                           -- searches a person has to look at
    review_id    INTEGER PRIMARY KEY,
    search_id    TEXT NOT NULL UNIQUE REFERENCES search (search_id) ON DELETE CASCADE,
    reason       TEXT NOT NULL CHECK (reason IN ('flagged by the system', 'customer says wrong')),
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'done')),
    note         TEXT NOT NULL DEFAULT '',
    resolved_by  INTEGER REFERENCES app_user (user_id) ON DELETE SET NULL,
    created_at   TEXT NOT NULL,
    resolved_at  TEXT,
    CHECK ((status = 'done') = (resolved_at IS NOT NULL))
);
CREATE INDEX ix_review_open ON review_task (status, created_at);

-- ---------------------------------------------------------------- running the shop system
CREATE TABLE audit_log (                             -- who changed what
    audit_id    INTEGER PRIMARY KEY,
    user_id     INTEGER REFERENCES app_user (user_id) ON DELETE SET NULL,
    action      TEXT NOT NULL,
    entity      TEXT NOT NULL,
    entity_id   TEXT NOT NULL,
    detail      TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);
CREATE INDEX ix_audit_time ON audit_log (created_at);

CREATE TABLE alert_event (
    alert_id   INTEGER PRIMARY KEY,
    rule       TEXT NOT NULL,
    level      TEXT NOT NULL CHECK (level IN ('warning', 'critical')),
    message    TEXT NOT NULL,
    opened_at  TEXT NOT NULL,
    closed_at  TEXT
);
CREATE UNIQUE INDEX ux_alert_open ON alert_event (rule) WHERE closed_at IS NULL;   -- one open alert per rule

-- Counters that go up on every change, so the search engines know when to load the data again.
CREATE TABLE change_counter (
    topic  TEXT PRIMARY KEY,
    value  INTEGER NOT NULL
) WITHOUT ROWID;
INSERT INTO change_counter (topic, value) VALUES ('catalogue', 0), ('gallery', 0);

CREATE TRIGGER part_added AFTER INSERT ON part BEGIN
    UPDATE change_counter SET value = value + 1 WHERE topic = 'catalogue';
END;
CREATE TRIGGER part_changed AFTER UPDATE ON part BEGIN
    UPDATE change_counter SET value = value + 1 WHERE topic = 'catalogue';
END;
CREATE TRIGGER part_removed AFTER DELETE ON part BEGIN
    UPDATE change_counter SET value = value + 1 WHERE topic = 'catalogue';
END;
CREATE TRIGGER photo_added AFTER INSERT ON gallery_photo BEGIN
    UPDATE change_counter SET value = value + 1 WHERE topic = 'gallery';
END;
CREATE TRIGGER photo_removed AFTER DELETE ON gallery_photo BEGIN
    UPDATE change_counter SET value = value + 1 WHERE topic = 'gallery';
END;
