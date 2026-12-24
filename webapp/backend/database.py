"""SQLite: open, upgrade, back up, restore.

One file per environment. Every request opens its own short connection (cheap in SQLite) and works in
one transaction: all of it is saved, or nothing is. Foreign keys are always on. WAL mode lets
customers search while the staff saves.
"""
import re
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

MIGRATIONS = Path(__file__).parent / "migrations"
CORE_TABLES = ("part_type", "brand", "part", "app_user", "search", "feedback", "review_task", "audit_log")


class BackupError(RuntimeError):
    """A backup file is missing, damaged or not ours."""


def now():
    """UTC time as text, the same format everywhere: 2026-12-22T11:30:00Z."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _open(path, read_only=False):
    if read_only:
        conn = sqlite3.connect(f"{Path(path).as_uri()}?mode=ro", uri=True, timeout=10, isolation_level=None,
                               check_same_thread=False)
    else:
        conn = sqlite3.connect(path, timeout=10, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


class Database:
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def reading(self):
        conn = _open(self.path)
        try:
            conn.execute("BEGIN")
            yield conn
        finally:
            conn.close()                                       # a read has nothing to save

    @contextmanager
    def writing(self):
        conn = _open(self.path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------ upgrades
    def migrate(self, folder=MIGRATIONS):
        """Run the numbered .sql files this database has not seen yet. Returns their names."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = _open(self.path)
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("CREATE TABLE IF NOT EXISTS schema_migration "
                         "(version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)")
            done = {r["version"] for r in conn.execute("SELECT version FROM schema_migration")}
            applied = []
            for file in sorted(Path(folder).glob("[0-9]*.sql")):
                version = int(file.name.split("_")[0])
                if version not in done:
                    self._apply(conn, version, file)
                    applied.append(file.name)
            return applied
        finally:
            conn.close()

    @staticmethod
    def _apply(conn, version, file):
        """One file = one transaction: a broken upgrade leaves the old database as it was."""
        sql = file.read_text(encoding="utf-8")
        record = f"INSERT INTO schema_migration VALUES ({version}, '{file.name}', '{now()}');"  # noqa: S608 (our files)
        try:
            conn.executescript(f"BEGIN;\n{sql}\n{record}\nCOMMIT;")
        except sqlite3.Error:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise

    def version(self):
        with self.reading() as conn:
            return conn.execute("SELECT MAX(version) FROM schema_migration").fetchone()[0]

    # ------------------------------------------------------------ backup and recovery
    def backup(self, folder, keep=14, stamp=None):
        """Copy the live database (safe while people use it), check the copy, delete the oldest ones."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        stamp = stamp or datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        target = folder / f"parts_{stamp}.db"
        source, copy = _open(self.path), sqlite3.connect(target)
        try:
            source.backup(copy)
            copy.execute("PRAGMA journal_mode = DELETE")       # one plain file, easy to move
        finally:
            copy.close()
            source.close()
        check_file(target)
        for old in list_backups(folder)[keep:]:
            old.unlink()
        return target

    def restore(self, backup_file):
        """Put a backup back. The present database is kept next to it as *.before_restore."""
        backup_file = Path(backup_file)
        check_file(backup_file)
        saved = None
        if self.path.exists():
            saved = self.path.with_suffix(".before_restore")
            self._copy_aside(saved)
        for extra in ("-wal", "-shm"):
            Path(f"{self.path}{extra}").unlink(missing_ok=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(backup_file, self.path)
        self.migrate()
        return saved

    def _copy_aside(self, target):
        """Keep the present file even when it is damaged (then a plain file copy is all we can do)."""
        try:
            source, copy = _open(self.path), sqlite3.connect(target)
            try:
                source.backup(copy)
            finally:
                copy.close()
                source.close()
        except sqlite3.Error:
            shutil.copyfile(self.path, target)


def check_file(path):
    """Row counts of a healthy database file, else BackupError."""
    path = Path(path)
    if not path.is_file():
        raise BackupError(f"no such file: {path.name}")
    try:
        conn = _open(path, read_only=True)
        try:
            result = conn.execute("PRAGMA integrity_check").fetchone()[0]
            if result != "ok":
                raise BackupError(f"{path.name} is damaged: {result}")
            if conn.execute("PRAGMA foreign_key_check").fetchone():
                raise BackupError(f"{path.name} has broken links between tables")
            return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in CORE_TABLES}  # noqa: S608
        finally:
            conn.close()
    except sqlite3.DatabaseError as e:
        raise BackupError(f"{path.name} is not a Car Part Finder database: {e}") from e


def list_backups(folder):
    """Backup files, newest first."""
    files = [p for p in Path(folder).glob("parts_*.db") if re.fullmatch(r"parts_\d{8}_\d{6}(_\d+)?\.db", p.name)]
    return sorted(files, key=lambda p: p.name, reverse=True)
