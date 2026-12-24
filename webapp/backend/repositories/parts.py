"""Part types, brands, parts and the cars they fit."""
import re

from car_part_retrieval.hybrid_decision import fold

from ..database import now
from ..fitment import parse_fits

PART_COLUMNS = """
    p.part_id, p.part_number, p.number_key, p.name, p.description, p.fit_note, p.price_usd, p.stock_quantity,
    p.rating, p.rating_count, p.is_active, p.created_at, p.updated_at, p.external_id,
    t.code AS type_code, t.display_name AS type_name, b.name AS brand, s.name AS source"""
PART_FROM = """
    FROM part p JOIN part_type t USING (part_type_id)
    LEFT JOIN brand b USING (brand_id) LEFT JOIN data_source s USING (source_id)"""
EDITABLE = ("part_number", "name", "description", "price_usd", "stock_quantity")


class DuplicatePart(ValueError):
    """Another part already has this number (spaces, dashes and O/0 I/1 S/5 B/8 do not count)."""


def word_query(text):
    """What a person types -> an FTS5 query. Every word must appear; the last letters may be missing."""
    words = re.findall(r"\w+", text, flags=re.UNICODE)
    return " ".join(f'"{w}"*' for w in words[:12])


class Parts:
    def __init__(self, conn):
        self.conn = conn

    # ------------------------------------------------------------ reading
    def types(self, with_parts_only=False):
        rows = self.conn.execute(
            "SELECT t.part_type_id, t.code, t.display_name, COUNT(p.part_id) AS n_parts "
            "FROM part_type t LEFT JOIN part p ON p.part_type_id = t.part_type_id AND p.is_active = 1 "
            "GROUP BY t.part_type_id ORDER BY t.display_name").fetchall()
        return [r for r in rows if r["n_parts"] or not with_parts_only]

    def type_ids(self):
        return {r["code"]: r["part_type_id"] for r in self.conn.execute("SELECT code, part_type_id FROM part_type")}

    def brands(self, limit=500):
        return [r["name"] for r in self.conn.execute(
            "SELECT b.name FROM brand b WHERE EXISTS (SELECT 1 FROM part p WHERE p.brand_id = b.brand_id "
            "AND p.is_active = 1) ORDER BY b.name LIMIT ?", (limit,))]

    def get(self, part_id):
        return self.conn.execute(f"SELECT {PART_COLUMNS} {PART_FROM} WHERE p.part_id = ?", (part_id,)).fetchone()

    def by_number(self, number):
        return self.conn.execute(f"SELECT {PART_COLUMNS} {PART_FROM} WHERE p.number_key = ?",
                                 (fold(number),)).fetchone()

    def many(self, part_ids):
        """The parts in the same order as part_ids."""
        ids = list(part_ids)
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        found = {r["part_id"]: r for r in self.conn.execute(
            f"SELECT {PART_COLUMNS} {PART_FROM} WHERE p.part_id IN ({marks})", ids)}
        return [found[i] for i in ids if i in found]

    def top_of_type(self, type_code, limit=6, first=None):
        """The most-rated parts of a type; part `first` (the closest one) is put in front."""
        rows = self.conn.execute(
            f"SELECT {PART_COLUMNS} {PART_FROM} WHERE t.code = ? AND p.is_active = 1 AND p.part_id IS NOT ? "
            "ORDER BY p.rating_count DESC, p.part_id LIMIT ?", (type_code, first, limit)).fetchall()
        return (self.many([first]) + rows)[:limit] if first else rows

    def browse(self, words="", type_code="", brand="", page=1, size=24, show_hidden=False):
        """One page of the catalogue and the total number of hits."""
        source, where, args = "part p", [] if show_hidden else ["p.is_active = 1"], []
        if words.strip():                                       # CROSS JOIN: SQLite reads the few hits first
            source = ("(SELECT rowid AS part_id FROM part_words WHERE part_words MATCH ? UNION "
                      "SELECT part_id FROM part WHERE LENGTH(?) >= 3 AND number_key >= ? AND number_key < ? || '~')"
                      " hit CROSS JOIN part p USING (part_id)")
            key = fold(words)
            args += [word_query(words) or '""', key, key, key]
        if type_code:
            where.append("p.part_type_id = (SELECT part_type_id FROM part_type WHERE code = ?)")
            args.append(type_code)
        if brand:
            where.append("p.brand_id = (SELECT brand_id FROM brand WHERE name = ?)")
            args.append(brand)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        total = self.conn.execute(f"SELECT COUNT(*) FROM {source} {clause}", args).fetchone()[0]
        shown = self.conn.execute(                              # first only which parts, then their details
            f"SELECT p.part_id FROM {source} {clause} ORDER BY p.rating_count DESC, p.part_id LIMIT ? OFFSET ?",
            [*args, size, (max(page, 1) - 1) * size])
        return self.many(r["part_id"] for r in shown), total

    def fits(self, part_id):
        return self.conn.execute(
            "SELECT v.make, v.model, f.year_from, f.year_to FROM part_fitment f JOIN vehicle v USING (vehicle_id) "
            "WHERE f.part_id = ? ORDER BY v.make, v.model, f.year_from", (part_id,)).fetchall()

    def search_rows(self):
        """Every active part with the columns the search engines read, in a fixed order."""
        return self.conn.execute(
            "SELECT p.part_id, p.part_number, t.code AS category, p.name, COALESCE(b.name, '') AS brand, "
            "p.description, p.rating_count FROM part p JOIN part_type t USING (part_type_id) "
            "LEFT JOIN brand b USING (brand_id) WHERE p.is_active = 1 ORDER BY p.part_id").fetchall()

    def listing_ids(self):
        """The id that each part has in the source of the catalogue (it names the photo of the listing)."""
        return self.conn.execute("SELECT part_id, external_id FROM part WHERE external_id IS NOT NULL").fetchall()

    def type_names(self):
        """{name key: type code} of the known names of the types that have an active part."""
        return {r["name_key"]: r["code"] for r in self.conn.execute(
            "SELECT n.name_key, t.code FROM part_type_name n JOIN part_type t USING (part_type_id) "
            "WHERE EXISTS (SELECT 1 FROM part p WHERE p.part_type_id = t.part_type_id AND p.is_active = 1)")}

    # ------------------------------------------------------------ writing
    def add_type(self, code, display_name=None):
        code = code.strip().upper()
        self.conn.execute("INSERT INTO part_type (code, display_name) VALUES (?, ?) ON CONFLICT (code) DO NOTHING",
                          (code, display_name or code.capitalize()))
        return self.conn.execute("SELECT part_type_id FROM part_type WHERE code = ?", (code,)).fetchone()[0]

    def add_type_name(self, key, name, language, type_code):
        self.conn.execute(
            "INSERT INTO part_type_name (name_key, name, language, part_type_id) "
            "SELECT ?, ?, ?, part_type_id FROM part_type WHERE code = ? ON CONFLICT (name_key) DO NOTHING",
            (key, name, language, type_code))

    def _id_of(self, table, name):
        """Row id of a brand or data source by name; it is added when it is new."""
        name = (name or "").strip()
        if not name:
            return None
        id_column = {"brand": "brand_id", "data_source": "source_id"}[table]
        self.conn.execute(f"INSERT INTO {table} (name) VALUES (?) ON CONFLICT (name) DO NOTHING", (name,))
        return self.conn.execute(f"SELECT {id_column} FROM {table} WHERE name = ?", (name,)).fetchone()[0]

    def _values(self, data):
        return {**{k: data.get(k) for k in EDITABLE}, "description": data.get("description") or "",
                "number_key": fold(data["part_number"]), "brand_id": self._id_of("brand", data.get("brand")),
                "part_type_id": self.type_ids()[data["type_code"]], "updated_at": now()}

    def add(self, data):
        """data: part_number, type_code, name + optional brand, fits, price_usd, stock_quantity ..."""
        values = self._values(data)
        if self.by_number(data["part_number"]):
            raise DuplicatePart(data["part_number"])
        values |= {"created_at": data.get("created_at") or values["updated_at"],
                   "source_id": self._id_of("data_source", data.get("source")),
                   "external_id": data.get("external_id") or None, "rating": data.get("rating"),
                   "rating_count": data.get("rating_count") or 0}
        columns = ", ".join(values)
        cur = self.conn.execute(f"INSERT INTO part ({columns}) VALUES ({', '.join('?' * len(values))})",
                                list(values.values()))
        self.set_fits(cur.lastrowid, data.get("fits") or "")
        return cur.lastrowid

    def change(self, part_id, data):
        values = self._values(data)
        other = self.by_number(data["part_number"])
        if other and other["part_id"] != part_id:
            raise DuplicatePart(data["part_number"])
        sets = ", ".join(f"{k} = ?" for k in values)
        self.conn.execute(f"UPDATE part SET {sets} WHERE part_id = ?", [*values.values(), part_id])
        self.set_fits(part_id, data.get("fits") or "")

    def set_fits(self, part_id, text):
        """Cars go to vehicle + part_fitment; text that names no exact car and years stays a note."""
        cars, note = parse_fits(text)
        self.conn.execute("DELETE FROM part_fitment WHERE part_id = ?", (part_id,))
        self.conn.execute("UPDATE part SET fit_note = ? WHERE part_id = ?", (note, part_id))
        for make, model, y0, y1 in cars:
            self.conn.execute("INSERT INTO vehicle (make, model) VALUES (?, ?) ON CONFLICT DO NOTHING", (make, model))
            self.conn.execute(
                "INSERT INTO part_fitment (part_id, vehicle_id, year_from, year_to) "
                "SELECT ?, vehicle_id, ?, ? FROM vehicle WHERE make = ? AND model = ? ON CONFLICT DO NOTHING",
                (part_id, y0, y1, make, model))

    def set_active(self, part_id, active):
        """Hide a part (or show it again). Parts are not deleted, so old searches stay readable."""
        self.conn.execute("UPDATE part SET is_active = ?, updated_at = ? WHERE part_id = ?",
                          (int(active), now(), part_id))
