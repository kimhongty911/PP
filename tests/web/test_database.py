"""The database: rules it enforces itself, upgrades, transactions, backup and recovery, speed with many parts."""
import shutil
import sqlite3
import time

import pytest

from car_part_retrieval.hybrid_decision import match_part_numbers
from backend.catalogue_files import check_file, export_csv, import_rows
from backend.database import MIGRATIONS, BackupError, Database, check_file as check_database, list_backups
from backend.fitment import fits_text, parse_fits
from backend.repositories import Parts, Searches, Users

from .conftest import one, rows

req = pytest.mark.req


# ---------------------------------------------------------------- rules inside the database
@pytest.mark.parametrize("sql", [
    "UPDATE part SET price_usd = -1 WHERE part_id = 1", "UPDATE part SET stock_quantity = -1 WHERE part_id = 1",
    "UPDATE part SET rating = 6 WHERE part_id = 1", "UPDATE part SET part_type_id = 999 WHERE part_id = 1",
    "UPDATE part SET number_key = (SELECT number_key FROM part WHERE part_id = 2) WHERE part_id = 1",
    "UPDATE part SET is_active = 2 WHERE part_id = 1", "UPDATE part SET name = '  ' WHERE part_id = 1",
    "DELETE FROM part_type WHERE part_type_id = (SELECT part_type_id FROM part WHERE part_id = 1)",
    "INSERT INTO app_user (username, password_hash, role, created_at) VALUES ('SOKHA', 'x', 'admin', 'now')",
    "UPDATE app_user SET role = 'boss'", "INSERT INTO part_fitment VALUES (1, 1, 2020, 2010)"])
@req("NFR-08", "FR-14")
def test_wrong_data_is_refused_by_the_database_itself(db, sql):
    with pytest.raises(sqlite3.IntegrityError), db.writing() as conn:
        conn.execute(sql)


@req("NFR-08")
def test_all_or_nothing(db):
    with pytest.raises(RuntimeError), db.writing() as conn:
        conn.execute("DELETE FROM part")
        raise RuntimeError("power cut in the middle")
    assert one(db, "SELECT COUNT(*) FROM part") == 14


@req("NFR-08")
def test_customers_can_read_while_the_staff_saves(db):
    with db.writing() as w:
        w.execute("UPDATE part SET name = 'new name' WHERE part_id = 1")
        assert one(db, "SELECT COUNT(*) FROM part WHERE name = 'new name'") == 0    # not saved yet, and no waiting
    assert one(db, "SELECT COUNT(*) FROM part WHERE name = 'new name'") == 1


@req("NFR-09")
def test_every_fact_is_stored_once(db):
    """Third normal form: names of types, brands and cars live in their own tables."""
    assert one(db, "SELECT COUNT(*) FROM brand WHERE name = 'Bosch'") == 1       # used by two parts
    with db.writing() as conn:
        conn.execute("UPDATE brand SET name = 'Robert Bosch' WHERE name = 'Bosch'")
        assert Parts(conn).browse(brand="Robert Bosch")[1] == 2


# ---------------------------------------------------------------- upgrades
@req("NFR-09")
def test_upgrades_run_once_and_in_order(tmp_path):
    base = Database(tmp_path / "a.db")
    assert base.migrate() == [p.name for p in sorted(MIGRATIONS.glob("*.sql"))]
    assert base.migrate() == [] and base.version() == len(list(MIGRATIONS.glob("*.sql")))


@req("NFR-08", "NFR-09")
def test_broken_upgrade_changes_nothing(db, tmp_path):
    folder = tmp_path / "upgrades"
    folder.mkdir()
    (folder / "900_broken.sql").write_text("CREATE TABLE new_table (x); INSERT INTO no_such_table VALUES (1);")
    with pytest.raises(sqlite3.Error):
        db.migrate(folder)
    assert one(db, "SELECT COUNT(*) FROM sqlite_master WHERE name = 'new_table'") == 0
    assert one(db, "SELECT COUNT(*) FROM part") == 14


# ---------------------------------------------------------------- backup and recovery
@req("FR-22", "NFR-08")
def test_lost_database_comes_back_from_the_backup(db, settings):
    db.backup(settings.backup_dir)
    with db.writing() as conn:
        conn.execute("DELETE FROM part")
    settings.db_path.write_bytes(b"the disk is damaged")
    start = time.perf_counter()
    saved = db.restore(list_backups(settings.backup_dir)[0])
    assert time.perf_counter() - start < 60
    assert check_database(db.path)["part"] == 14 and saved.read_bytes() == b"the disk is damaged"


@req("FR-22")
def test_only_the_newest_backups_are_kept(db, tmp_path):
    for day in range(1, 6):
        db.backup(tmp_path / "b", keep=3, stamp=f"2026010{day}_120000")
    assert [p.name for p in list_backups(tmp_path / "b")] == [f"parts_2026010{d}_120000.db" for d in (5, 4, 3)]


@req("FR-22", "NFR-08")
def test_a_bad_backup_is_never_put_back(db, tmp_path):
    good = db.backup(tmp_path)
    damaged = tmp_path / "parts_20200101_000000.db"
    data = bytearray(good.read_bytes())
    data[4096:12288] = b"\0" * 8192
    damaged.write_bytes(data)
    text = tmp_path / "parts_20200102_000000.db"
    text.write_text("hello")
    other = tmp_path / "parts_20200103_000000.db"
    sqlite3.connect(other).execute("CREATE TABLE x (y)").connection.close()
    for bad in (damaged, text, other, tmp_path / "nothing.db"):
        with pytest.raises(BackupError):
            db.restore(bad)
    assert one(db, "SELECT COUNT(*) FROM part") == 14


@req("FR-22", "NFR-08")
def test_backup_with_broken_links_is_found(db, tmp_path):
    file = tmp_path / "parts_20200101_000000.db"
    shutil.copyfile(db.backup(tmp_path), file)
    conn = sqlite3.connect(file)
    conn.execute("UPDATE part SET brand_id = 9999 WHERE part_id = 1")
    conn.commit()
    conn.close()
    with pytest.raises(BackupError, match="broken links"):
        check_database(file)


# ---------------------------------------------------------------- CSV and cars
@req("FR-15")
def test_out_and_in_again_gives_the_same_catalogue(db):
    with db.reading() as conn:
        first = export_csv(conn)
        checked = check_file(conn, first.encode())
    assert not checked.problems and (checked.n_new, checked.n_changed) == (0, 14)
    with db.writing() as conn:
        import_rows(conn, checked.rows)
        assert export_csv(conn) == first


@req("FR-15", "NFR-06")
def test_formulas_cannot_run_in_excel(db):
    with db.writing() as conn:
        Parts(conn).add({"part_number": "EVIL-001", "type_code": "RIM", "name": "=HYPERLINK(\"http://x\")"})
        text = export_csv(conn)
    assert "'=HYPERLINK" in text and "\n=HYPERLINK" not in text and ",=HYPERLINK" not in text


@pytest.mark.parametrize("text, cars", [
    ("Toyota Camry 2012-2017", [("Toyota", "Camry", 2012, 2017)]),
    ("Toyota Camry 2012-2017; chevy Silverado 1500 2007 - 2013", [("Toyota", "Camry", 2012, 2017), ("Chevrolet", "Silverado 1500", 2007, 2013)]),
    ("2007-2016 Nissan Altima", [("Nissan", "Altima", 2007, 2016)]),
    ("Toyota Camry 2017-2012", []), ("2002-2012 for Dodge Jeep 3.7L V6", []), ("fits most cars", []), ("", []),
    ("Toyota Camry 2012-2017; and others", [])])
@req("FR-14")
def test_cars_a_part_fits(text, cars):
    found, note = parse_fits(text)
    assert found == cars and note == ("" if cars else text)
    if cars:
        again = fits_text([dict(zip(("make", "model", "year_from", "year_to"), c)) for c in cars])
        assert parse_fits(again) == (cars, "")


# ---------------------------------------------------------------- repositories
@req("FR-18", "NFR-06")
def test_new_password_ends_all_sessions(db):
    with db.writing() as conn:
        users = Users(conn)
        me = users.by_name("dara")["user_id"]
        users.start_session("hash", me, "csrf", "2099-01-01T00:00:00Z")
        assert users.session("hash")["username"] == "dara"
        users.set_password(me, "x")
        assert users.session("hash") is None


@req("FR-12")
def test_two_people_cannot_finish_the_same_review(service, db):
    found = service.by_text("car battery")
    with db.writing() as conn:
        s = Searches(conn)
        s.give_feedback(found.search_id, False, "")
        s.give_feedback(found.search_id, False, "still wrong")                  # one task, not two
        number = s.reviews()[0]["review_id"]
        assert s.finish_review(number, 1, "first") and not s.finish_review(number, 2, "second")
        assert [r["note"] for r in s.reviews("done")] == ["first"]


# ---------------------------------------------------------------- speed with many parts
@req("NFR-03")
def test_catalogue_stays_fast_with_20000_parts(db):
    with db.writing() as conn:
        kinds = [r["part_type_id"] for r in conn.execute("SELECT part_type_id FROM part_type")]
        conn.executemany(
            "INSERT INTO part (part_number, number_key, part_type_id, brand_id, name, rating_count, created_at, updated_at) "
            "VALUES (?, ?, ?, 1, ?, ?, 'x', 'x')",
            [(f"TEST-{i:06d}", f"TE5T{i:06d}", kinds[i % len(kinds)], f"Test part {i} ceramic", i % 977) for i in range(20_000)])
    slowest = {}
    for name, args in {"all": {}, "type": {"type_code": "BRAKE PAD"}, "words": {"words": "ceramic front"},
                       "number": {"words": "TEST-0199"}, "page 100": {"page": 100}}.items():
        times = []
        for _ in range(5):
            start = time.perf_counter()
            with db.reading() as conn:
                Parts(conn).browse(**args)
            times.append(time.perf_counter() - start)
        slowest[name] = sorted(times)[2]                                         # the middle one: no lucky or unlucky run
    assert max(slowest.values()) < 0.5, slowest


@req("NFR-03")
def test_a_long_label_is_compared_quickly_with_20000_numbers():
    numbers = [f"{chr(65 + i % 26)}{i * 7919 % 1_000_000:06d}{chr(65 + i % 7)}" for i in range(20_000)]
    label = [f"PART NO. {numbers[777][:-1]}", *(f"Line {i} on the box 2024-{i:03d} 12 V 45 Ah" for i in range(40))]
    match_part_numbers(["warm up"], numbers)                                    # prepares the numbers once
    start = time.perf_counter()
    hits = match_part_numbers(label, numbers)
    assert time.perf_counter() - start < 3
    assert numbers[777] in [h.part_number for h in hits] and {h.kind for h in hits} == {"close"}


@req("NFR-03")
def test_searches_by_number_and_type_use_an_index(db):
    plans = {"number": ("SELECT * FROM part WHERE number_key = ?", "sqlite_autoindex_part"),
             "type": ("SELECT * FROM part WHERE part_type_id = ? AND is_active = 1 ORDER BY rating_count DESC LIMIT 6", "ix_part_type_popular"),
             "popular": ("SELECT * FROM part WHERE is_active = ? ORDER BY rating_count DESC, part_id LIMIT 24", "ix_part_popular"),
             "day": ("SELECT * FROM search WHERE created_at >= ?", "ix_search_time"),
             "review": ("SELECT * FROM review_task WHERE status = ? ORDER BY created_at DESC", "ix_review_open")}
    for name, (sql, index) in plans.items():
        plan = " ".join(r["detail"] for r in rows(db, f"EXPLAIN QUERY PLAN {sql}", "x"))
        assert index in plan and "SCAN" not in plan and "TEMP B-TREE" not in plan, (name, plan)
