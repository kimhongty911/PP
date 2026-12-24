"""The catalogue as a CSV file: check it, bring it in, write it out.

Columns (docs/SHOP_CATALOGUE.md): part_number, category, name are needed; brand, description, fits,
price_usd, stock_quantity, rating, n_ratings, created_at, data_source, product_id are optional.
Every row is checked. Good rows can be imported while the bad ones are listed with the reason.
"""
import csv
import io
from dataclasses import dataclass, field

from car_part_retrieval.hybrid_decision import MIN_LEN, fold

from .fitment import fits_text
from .repositories import Parts

NEEDED = ("part_number", "category", "name")
EXPORT = ("part_number", "category", "name", "brand", "fits", "price_usd", "stock_quantity", "description")
MAX_ROWS = 100_000


@dataclass
class CheckedFile:
    rows: list = field(default_factory=list)           # good rows, ready for Parts.add()/change()
    problems: list = field(default_factory=list)       # (line in the file, what is wrong)
    n_new: int = 0
    n_changed: int = 0


def _number(text, kind, name, low=0, high=None):
    text = str(text or "").strip().lstrip("$").replace(",", "")
    if not text:
        return None
    try:
        value = kind(text)
    except ValueError:
        raise ValueError(f"{name} is not a number: {text[:30]!r}") from None
    if value < low or (high is not None and value > high):
        raise ValueError(f"{name} is out of range: {text[:30]}")
    return value


def check_row(row, types):
    """One CSV row (dict) -> values for the database. Raises ValueError with a reason people understand."""
    r = {k: str(v or "").strip() for k, v in row.items() if k}
    missing = [c for c in NEEDED if not r.get(c)]
    if missing:
        raise ValueError(f"empty: {', '.join(missing)}")
    if len(fold(r["part_number"])) < MIN_LEN:
        raise ValueError(f"part number {r['part_number']!r} is too short: it needs {MIN_LEN} letters or digits")
    code = r["category"].upper()
    if code not in types:
        raise ValueError(f"unknown part type {r['category']!r}")
    return {"part_number": r["part_number"][:60], "type_code": code, "name": r["name"][:400], "brand": r.get("brand"),
            "description": r.get("description", "")[:2000], "fits": r.get("fits", ""),
            "price_usd": _number(r.get("price_usd"), float, "price"),
            "stock_quantity": _number(r.get("stock_quantity"), int, "stock"),
            "rating": _number(r.get("rating"), float, "rating", high=5),
            "rating_count": _number(r.get("n_ratings"), int, "number of ratings") or 0,
            "created_at": r.get("created_at"), "source": r.get("data_source"), "external_id": r.get("product_id")}


def check_file(conn, data):
    """bytes of a CSV file -> CheckedFile. Nothing is saved."""
    out = CheckedFile()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        out.problems.append((1, "the file is not UTF-8 text: save it as 'CSV UTF-8' in Excel"))
        return out
    reader = csv.DictReader(io.StringIO(text))
    absent = [c for c in NEEDED if c not in (reader.fieldnames or [])]
    if absent:
        out.problems.append((1, f"missing column: {', '.join(absent)}"))
        return out
    types, seen = Parts(conn).type_ids(), {}
    known = {r["number_key"] for r in conn.execute("SELECT number_key FROM part")}
    for row in reader:
        line = reader.line_num
        try:
            if len(out.rows) >= MAX_ROWS:
                raise ValueError(f"only the first {MAX_ROWS} rows are read")
            values = check_row(row, types)
            key = fold(values["part_number"])
            if key in seen:
                raise ValueError(f"part number {values['part_number']} is already in line {seen[key]}")
        except ValueError as e:
            out.problems.append((line, str(e)))
            continue
        seen[key] = line
        out.rows.append(values)
        out.n_changed += key in known
        out.n_new += key not in known
    return out


def import_rows(conn, rows):
    """New numbers are added, known numbers are updated. Runs in one transaction."""
    parts = Parts(conn)
    for values in rows:
        old = parts.by_number(values["part_number"])
        if old:
            parts.change(old["part_id"], values)
        else:
            parts.add(values)


def _safe(value):
    """A cell that starts with = + - @ could run as a formula in Excel: put a ' in front."""
    text = "" if value is None else str(value)
    return f"'{text}" if text[:1] in ("=", "+", "-", "@") and not text.lstrip("+-").replace(".", "").isdigit() else text


def export_csv(conn):
    parts = Parts(conn)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(EXPORT)
    page = 1
    while True:
        rows, _ = parts.browse(page=page, size=500)
        for r in rows:
            writer.writerow([_safe(x) for x in (
                r["part_number"], r["type_code"], r["name"], r["brand"],
                fits_text(parts.fits(r["part_id"]), r["fit_note"]), r["price_usd"],
                r["stock_quantity"], r["description"])])
        if len(rows) < 500:
            return "\ufeff" + out.getvalue()
        page += 1
