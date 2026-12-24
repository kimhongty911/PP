-- The catalogue photo of a part as a vector (plain CLIP). A photo search puts the parts of the found type in order
-- with it: the parts that look most like the customer's photo come first.
CREATE TABLE part_photo_vector (
    part_id   INTEGER PRIMARY KEY REFERENCES part (part_id) ON DELETE CASCADE,
    clip_tag  TEXT NOT NULL,                         -- vectors of two models must never be compared
    vector    BLOB NOT NULL
);
CREATE TRIGGER part_photo_vector_added AFTER INSERT ON part_photo_vector BEGIN
    UPDATE change_counter SET value = value + 1 WHERE topic = 'catalogue';
END;
CREATE TRIGGER part_photo_vector_changed AFTER UPDATE ON part_photo_vector BEGIN
    UPDATE change_counter SET value = value + 1 WHERE topic = 'catalogue';
END;
