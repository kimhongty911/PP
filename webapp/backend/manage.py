"""Command line for the shop system.

    python -m backend.manage setup  --env dev                  database + real catalogue + part names
    python -m backend.manage migrate --env dev                 only bring an old database up to date
    python -m backend.manage run    --env dev                  start the web app
    python -m backend.manage stop   --env dev                  ask the running web app to stop
    python -m backend.manage add-user --env dev --name sokha --role admin      (prints a new password once)
    python -m backend.manage import --env dev --file my_shop.csv
    python -m backend.manage backup --env prod
    python -m backend.manage restore --env prod [--file parts_....db]          (default: the newest backup)
    python -m backend.manage check  --env prod                 database health and row counts
"""
import argparse
import secrets
import sys
import threading
import time
from pathlib import Path

from . import security
from .catalogue_files import check_file, import_rows
from .database import BackupError, Database, list_backups
from .database import check_file as check_database
from .repositories import Gallery, Parts, System, Users
from .settings import ENVIRONMENTS, load_settings

DISPLAY_NAMES = {"CARBERATOR": "Carburetor", "HEADLIGHTS": "Headlight", "TAILLIGHTS": "Taillight",
                 "GAS CAP": "Fuel cap", "LEAF SPRING": "Leaf spring"}   # the other folder names are fine as they are


def part_types(conn):
    """The 50 part types of the image model and their English and French names."""
    from car_part_retrieval.part_names import load_names, name_key
    names, parts = load_names(), Parts(conn)
    for code in sorted({category for _, _, category in names}):
        parts.add_type(code, DISPLAY_NAMES.get(code))
    for name, language, code in names:
        parts.add_type_name(name_key(name), name, language, code)


def default_catalogue():
    from car_part_retrieval.config import CATALOGUE
    files = CATALOGUE / "real_shop_catalogue.csv", CATALOGUE / "shop_catalogue.csv"
    return next((p for p in files if p.exists()), None)


def reuse_text_vectors(conn, folder=None):
    """BGE-M3 vectors that step 20 already computed (minutes on a CPU) are used again when the text is the same."""
    import numpy as np
    import pandas as pd

    from car_part_retrieval.config import OUTPUTS, TEXT_MODEL
    from car_part_retrieval.typed_search import row_text, vector_file

    from .catalogue_index import text_sha
    source = default_catalogue()
    if source is None:
        return 0
    cat = pd.read_csv(source, dtype=str).fillna("")
    texts = [row_text(r) for r in cat.to_dict("records")]
    file = vector_file(texts, folder or OUTPUTS / "typed_search")
    if not file.exists():
        return 0
    known = dict(zip(texts, np.load(file), strict=True))
    have = Gallery(conn).text_vectors(TEXT_MODEL)
    rows = [(r["part_id"], text_sha(t), known[t]) for r in Parts(conn).search_rows()
            if (t := row_text(dict(r))) in known and have.get(r["part_id"], ("",))[0] != text_sha(t)]
    Gallery(conn).save_text_vectors(TEXT_MODEL, rows)
    return len(rows)


def reuse_photo_vectors(conn, clip_tag, file=None):
    """The CLIP vectors of the catalogue photos that step 29 computed (12 minutes on a CPU). A part finds its vector by
    the id of its listing; a part without one is ranked by its text and its ratings."""
    import numpy as np

    from car_part_retrieval.config import catalogue_photo_file
    file = Path(file) if file else catalogue_photo_file(clip_tag)
    if not file.exists():
        return 0
    with np.load(file) as saved:
        known = dict(zip(saved["product_id"].tolist(), saved["vectors"], strict=True))
    have = Gallery(conn).part_photo_vectors(clip_tag)
    rows = [(r["part_id"], known[r["external_id"]]) for r in Parts(conn).listing_ids()
            if r["external_id"] in known and r["part_id"] not in have]
    Gallery(conn).save_part_photo_vectors(clip_tag, rows)
    return len(rows)


def reuse_vectors(db, clip_tag):
    """Fill in the vectors that the study already computed. Without this the first start computes them for minutes."""
    with db.writing() as conn:
        return reuse_text_vectors(conn), reuse_photo_vectors(conn, clip_tag)


def migrate(settings):
    db = Database(settings.db_path)
    print("upgrades run:", db.migrate() or "none, the database is up to date")
    print("text vectors added: {}, photo vectors added: {}".format(*reuse_vectors(db, settings.clip_tag)))


def setup(settings, file=None):
    db = Database(settings.db_path)
    print("upgrades run:", db.migrate() or "none, the database is up to date")
    file = Path(file) if file else default_catalogue()
    if file is None:
        sys.exit("No catalogue found: give yours with --file my_shop.csv (docs/SHOP_CATALOGUE.md).")
    with db.writing() as conn:
        part_types(conn)
        checked = check_file(conn, file.read_bytes())
        import_rows(conn, checked.rows)
        System(conn).log(None, "import", "catalogue", "",
                         f"{file.name}: {checked.n_new} new, {checked.n_changed} changed")
    reused, photos = reuse_vectors(db, settings.clip_tag)
    print(f"{file.name}: {checked.n_new} new parts, {checked.n_changed} updated, {len(checked.problems)} bad rows; "
          f"{reused} text vectors and {photos} photo vectors reused")
    for line, reason in checked.problems[:20]:
        print(f"  line {line}: {reason}")
    return checked


def add_user(settings, name, role, password=None):
    """Creates the account, or gives an existing one a new password. The password is shown only once."""
    password = password or secrets.token_urlsafe(12)
    problem = security.password_problem(password, name)
    if problem:
        sys.exit(problem)
    db = Database(settings.db_path)
    db.migrate()
    with db.writing() as conn:
        users, old = Users(conn), Users(conn).by_name(name)
        if old:
            users.set_password(old["user_id"], security.hash_password(password))
        else:
            users.add(name, security.hash_password(password), role)
        System(conn).log(None, "new password" if old else "add", "user", "", name)
    print(f"user {name}, password {password}   <- write it down, it is not shown again")
    return password


def restore(settings, file=None):
    backups = list_backups(settings.backup_dir)
    chosen = Path(file) if file else (backups[0] if backups else None)
    if chosen and not chosen.is_absolute() and not chosen.exists():
        chosen = settings.backup_dir / chosen
    if chosen is None:
        sys.exit(f"no backup in {settings.backup_dir}")
    saved = Database(settings.db_path).restore(chosen)
    print(f"restored {chosen.name}" + (f"; the database from before is {saved.name}" if saved else ""))
    return check_database(settings.db_path)


def stop_file(settings):
    return settings.folder / "stop.request"


def _stop_when_asked(server, file):
    """Works the same on Windows and Linux, and can never stop another program by mistake."""
    while not server.should_exit:
        if file.exists():
            file.unlink(missing_ok=True)
            server.should_exit = True                          # uvicorn finishes the open requests first
        time.sleep(0.3)


def run(settings):
    import uvicorn

    from .app import create_app
    if settings.db_path.exists() and not settings.fake_models:
        migrate(settings)
    server = uvicorn.Server(uvicorn.Config(create_app(settings), host=settings.host, port=settings.port,
                                           log_level="warning", server_header=False, timeout_graceful_shutdown=5))
    stop_file(settings).unlink(missing_ok=True)
    threading.Thread(target=_stop_when_asked, args=(server, stop_file(settings)), daemon=True).start()
    print(f"Car Part Finder ({settings.env}): http://{settings.host}:{settings.port}", flush=True)
    server.run()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "migrate", "run", "stop", "add-user", "import", "backup", "restore",
                                        "check"])
    ap.add_argument("--env", choices=ENVIRONMENTS, default="dev")
    ap.add_argument("--file")
    ap.add_argument("--name")
    ap.add_argument("--role", choices=["staff", "admin"], default="staff")
    args = ap.parse_args(argv)
    settings = load_settings(args.env)
    try:
        if args.command in ("setup", "import"):
            setup(settings, args.file)
        elif args.command == "add-user":
            add_user(settings, args.name or ap.error("give --name"), args.role)
        elif args.command == "backup":
            print("saved", Database(settings.db_path).backup(settings.backup_dir, settings.backups_kept))
        elif args.command == "restore":
            print(restore(settings, args.file))
        elif args.command == "check":
            print(check_database(settings.db_path))
        elif args.command == "migrate":
            migrate(settings)
        elif args.command == "stop":
            stop_file(settings).touch()
        else:
            run(settings)
    except BackupError as e:
        sys.exit(f"ERROR: {e}")


if __name__ == "__main__":
    main()
