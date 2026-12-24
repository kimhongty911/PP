-- Word index for the catalogue page (SQLite FTS5), kept in step by triggers.
-- It is a copy made for speed, like any index: the facts stay in table part.
CREATE VIRTUAL TABLE part_words USING fts5 (part_number, name, description, tokenize = 'unicode61 remove_diacritics 2');
INSERT INTO part_words (rowid, part_number, name, description)
    SELECT part_id, part_number, name, description FROM part;

CREATE TRIGGER part_words_added AFTER INSERT ON part BEGIN
    INSERT INTO part_words (rowid, part_number, name, description)
        VALUES (new.part_id, new.part_number, new.name, new.description);
END;
CREATE TRIGGER part_words_changed AFTER UPDATE OF part_number, name, description ON part BEGIN
    UPDATE part_words SET part_number = new.part_number, name = new.name, description = new.description
        WHERE rowid = new.part_id;
END;
CREATE TRIGGER part_words_removed AFTER DELETE ON part BEGIN
    DELETE FROM part_words WHERE rowid = old.part_id;
END;
