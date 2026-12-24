"""Searches, feedback and the review list."""
from ..database import now


class Searches:
    def __init__(self, conn):
        self.conn = conn

    def save(self, result):
        """result: backend.results.SearchResult. One search with everything that explains its answer."""
        types = {r["code"]: r["part_type_id"] for r in self.conn.execute("SELECT code, part_type_id FROM part_type")}
        words_type, words_score = result.label_meaning or (None, None)
        self.conn.execute(
            "INSERT INTO search (search_id, kind, query_text, photo_file, status, route, message, score, threshold, "
            "part_type_id, needs_check, model_version, duration_ms, created_at, label_type_id, label_score) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (result.search_id, result.kind, result.query_text, result.photo_file, result.status, result.route,
             result.message, result.score, result.threshold, types.get(result.type_code), int(result.needs_check),
             result.model_version, result.duration_ms, result.created_at, types.get(words_type), words_score))
        if result.found and result.found["type"] in types:
            self.conn.execute("INSERT INTO search_found_part VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                result.search_id, types[result.found["type"]], result.found["conf"], *result.found["box"],
                int(result.found["used"])))
        self.conn.executemany("INSERT INTO search_candidate VALUES (?, ?, ?, ?)", [
            (result.search_id, i, types[code], score)
            for i, (code, score) in enumerate(((c, s) for c, s in result.candidates if c in types), 1)])
        shown = [(p, 0) for p in result.part_ids] + [(p, 1) for p in result.hint_ids if p not in result.part_ids]
        self.conn.executemany("INSERT INTO search_part VALUES (?, ?, ?, ?)", [
            (result.search_id, i, part_id, hint) for i, (part_id, hint) in enumerate(shown, 1)])
        self.conn.executemany("INSERT INTO search_label_line VALUES (?, ?, ?, ?)", [
            (result.search_id, i, text, conf) for i, (text, conf) in enumerate(result.label_lines, 1)])
        self.conn.executemany("INSERT INTO search_tip VALUES (?, ?, ?)", [
            (result.search_id, i, tip) for i, tip in enumerate(result.tips, 1)])
        if result.needs_check:
            self.ask_review(result.search_id, "flagged by the system")

    def get(self, search_id):
        return self.conn.execute(
            "SELECT s.*, t.code AS type_code, t.display_name AS type_name, w.code AS label_type, "
            "w.display_name AS label_type_name, f.is_right, f.comment "
            "FROM search s LEFT JOIN part_type t USING (part_type_id) LEFT JOIN feedback f USING (search_id) "
            "LEFT JOIN part_type w ON w.part_type_id = s.label_type_id "
            "WHERE s.search_id = ?", (search_id,)).fetchone()

    def candidates(self, search_id):
        return self.conn.execute(
            "SELECT c.rank, c.score, t.code, t.display_name FROM search_candidate c "
            "JOIN part_type t USING (part_type_id) WHERE c.search_id = ? ORDER BY c.rank", (search_id,)).fetchall()

    def found_part(self, search_id):
        """The part that YOLOv8 found in the photo, or None."""
        return self.conn.execute(
            "SELECT f.*, t.code, t.display_name FROM search_found_part f JOIN part_type t USING (part_type_id) "
            "WHERE f.search_id = ?", (search_id,)).fetchone()

    def part_ids(self, search_id, hints=False):
        return [r["part_id"] for r in self.conn.execute(
            "SELECT part_id FROM search_part WHERE search_id = ? AND is_hint = ? ORDER BY rank",
            (search_id, int(hints)))]

    def label_lines(self, search_id):
        return self.conn.execute("SELECT text, confidence FROM search_label_line WHERE search_id = ? ORDER BY line_no",
                                 (search_id,)).fetchall()

    def tips(self, search_id):
        return [r["text"] for r in self.conn.execute(
            "SELECT text FROM search_tip WHERE search_id = ? ORDER BY tip_no", (search_id,))]

    def recent(self, limit=20):
        return self.conn.execute(
            "SELECT s.search_id, s.kind, s.query_text, s.status, s.route, s.score, s.duration_ms, s.created_at, "
            "t.display_name AS type_name, f.is_right FROM search s LEFT JOIN part_type t USING (part_type_id) "
            "LEFT JOIN feedback f USING (search_id) ORDER BY s.created_at DESC, s.search_id LIMIT ?",
            (limit,)).fetchall()

    # ------------------------------------------------------------ feedback and review
    def give_feedback(self, search_id, is_right, comment=""):
        """The customer's answer to "was this right?". A new answer replaces the old one."""
        self.conn.execute(
            "INSERT INTO feedback (search_id, is_right, comment, created_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (search_id) DO UPDATE SET is_right = excluded.is_right, comment = excluded.comment, "
            "created_at = excluded.created_at", (search_id, int(is_right), comment.strip()[:500], now()))
        if not is_right:
            self.ask_review(search_id, "customer says wrong")

    def ask_review(self, search_id, reason):
        self.conn.execute("INSERT INTO review_task (search_id, reason, created_at) VALUES (?, ?, ?) "
                          "ON CONFLICT (search_id) DO NOTHING", (search_id, reason, now()))

    def reviews(self, status="open", limit=50):
        return self.conn.execute(
            "SELECT r.*, s.kind, s.query_text, s.photo_file, s.status AS search_status, s.route, s.message, "
            "t.display_name AS type_name, f.comment, u.username AS resolved_by_name "
            "FROM review_task r JOIN search s USING (search_id) LEFT JOIN part_type t USING (part_type_id) "
            "LEFT JOIN feedback f USING (search_id) LEFT JOIN app_user u ON u.user_id = r.resolved_by "
            "WHERE r.status = ? ORDER BY r.created_at DESC LIMIT ?", (status, limit)).fetchall()

    def finish_review(self, review_id, user_id, note):
        """True when an open review was closed (False: it is gone, or a colleague was faster)."""
        cur = self.conn.execute(
            "UPDATE review_task SET status = 'done', note = ?, resolved_by = ?, resolved_at = ? "
            "WHERE review_id = ? AND status = 'open'", (note.strip()[:500], user_id, now(), review_id))
        return cur.rowcount == 1

    # ------------------------------------------------------------ numbers for the dashboard
    def totals(self, since):
        return self.conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(status = 'MATCH'), 0) AS matched, COALESCE(SUM(kind = 'photo'), 0) "
            "AS photos, COALESCE(AVG(duration_ms), 0) AS mean_ms, COALESCE(SUM(f.is_right = 1), 0) AS said_right, "
            "COALESCE(SUM(f.is_right = 0), 0) AS said_wrong "
            "FROM search s LEFT JOIN feedback f USING (search_id) WHERE s.created_at >= ?", (since,)).fetchone()

    def per_day(self, since):
        """Days in the time of the shop's computer (the database itself keeps UTC)."""
        return self.conn.execute(
            "SELECT DATE(created_at, 'localtime') AS day, SUM(status = 'MATCH') AS matched, "
            "SUM(status = 'NO MATCH') AS no_match FROM search WHERE created_at >= ? GROUP BY day ORDER BY day",
            (since,)).fetchall()

    def routes(self, since):
        return self.conn.execute("SELECT route, COUNT(*) AS n FROM search WHERE created_at >= ? "
                                 "GROUP BY route ORDER BY n DESC", (since,)).fetchall()

    def top_types(self, since, limit=8):
        return self.conn.execute(
            "SELECT t.display_name, COUNT(*) AS n FROM search s JOIN part_type t USING (part_type_id) "
            "WHERE s.created_at >= ? AND s.status = 'MATCH' GROUP BY t.part_type_id ORDER BY n DESC, 1 LIMIT ?",
            (since, limit)).fetchall()

    def open_reviews(self):
        return self.conn.execute("SELECT COUNT(*) FROM review_task WHERE status = 'open'").fetchone()[0]
