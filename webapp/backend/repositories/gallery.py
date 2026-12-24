"""The shop's own part photos and the vectors of the catalogue (text and photo): what the models search in."""
import numpy as np

from ..database import now


class Gallery:
    def __init__(self, conn):
        self.conn = conn

    def vectors(self, clip_tag):
        """(vectors, type codes) of the shop's photos for one CLIP model."""
        rows = self.conn.execute(
            "SELECT g.embedding, t.code FROM gallery_photo g JOIN part_type t USING (part_type_id) "
            "WHERE g.clip_tag = ? ORDER BY g.photo_id", (clip_tag,)).fetchall()
        if not rows:
            return None, []
        return np.stack([np.frombuffer(r["embedding"], dtype="float32") for r in rows]), [r["code"] for r in rows]

    def add(self, type_code, file_name, sha256, clip_tag, vector, user_id):
        """False when this photo is already in the gallery."""
        cur = self.conn.execute(
            "INSERT INTO gallery_photo (part_type_id, file_name, sha256, clip_tag, embedding, added_by, added_at) "
            "SELECT part_type_id, ?, ?, ?, ?, ?, ? FROM part_type WHERE code = ? ON CONFLICT (sha256) DO NOTHING",
            (file_name, sha256, clip_tag, np.asarray(vector, dtype="float32").tobytes(), user_id, now(), type_code))
        return cur.rowcount == 1

    def recent(self, limit=24):
        return self.conn.execute(
            "SELECT g.photo_id, g.file_name, g.added_at, t.display_name, u.username FROM gallery_photo g "
            "JOIN part_type t USING (part_type_id) LEFT JOIN app_user u ON u.user_id = g.added_by "
            "ORDER BY g.photo_id DESC LIMIT ?", (limit,)).fetchall()

    def file_name(self, photo_id):
        row = self.conn.execute("SELECT file_name FROM gallery_photo WHERE photo_id = ?", (photo_id,)).fetchone()
        return row["file_name"] if row else None

    def remove(self, photo_id):
        """The file name of the removed photo, or None."""
        row = self.conn.execute("DELETE FROM gallery_photo WHERE photo_id = ? RETURNING file_name",
                                (photo_id,)).fetchone()
        return row["file_name"] if row else None

    # ------------------------------------------------------------ text vectors of the catalogue
    def text_vectors(self, model):
        """{part_id: (sha1 of its text, vector)} made by this model."""
        return {r["part_id"]: (r["text_sha1"], np.frombuffer(r["vector"], dtype="float32")) for r in self.conn.execute(
            "SELECT part_id, text_sha1, vector FROM part_vector WHERE model = ?", (model,))}

    def save_text_vectors(self, model, rows):
        """rows: (part_id, sha1, vector). A part has one vector: a new one replaces the old one."""
        self.conn.executemany(
            "INSERT INTO part_vector (part_id, model, text_sha1, vector) VALUES (?, ?, ?, ?) ON CONFLICT (part_id) "
            "DO UPDATE SET model = excluded.model, text_sha1 = excluded.text_sha1, vector = excluded.vector",
            [(i, model, sha, np.asarray(v, dtype="float32").tobytes()) for i, sha, v in rows])

    # ------------------------------------------------------------ photo vectors of the catalogue
    def part_photo_vectors(self, clip_tag):
        """{part_id: vector of its catalogue photo} made by this CLIP model."""
        return {r["part_id"]: np.frombuffer(r["vector"], dtype="float32") for r in self.conn.execute(
            "SELECT part_id, vector FROM part_photo_vector WHERE clip_tag = ?", (clip_tag,))}

    def save_part_photo_vectors(self, clip_tag, rows):
        """rows: (part_id, vector). A part has one catalogue photo: a new vector replaces the old one."""
        self.conn.executemany(
            "INSERT INTO part_photo_vector (part_id, clip_tag, vector) VALUES (?, ?, ?) ON CONFLICT (part_id) "
            "DO UPDATE SET clip_tag = excluded.clip_tag, vector = excluded.vector",
            [(i, clip_tag, np.asarray(v, dtype="float32").tobytes()) for i, v in rows])
