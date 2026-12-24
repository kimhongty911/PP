"""Change counters, the audit log and alerts."""
from ..database import now


class System:
    def __init__(self, conn):
        self.conn = conn

    def counter(self, topic):
        """Goes up on every change of the topic (triggers in 001_schema.sql)."""
        return self.conn.execute("SELECT value FROM change_counter WHERE topic = ?", (topic,)).fetchone()[0]

    # ------------------------------------------------------------ audit log
    def log(self, user_id, action, entity, entity_id="", detail=""):
        self.conn.execute(
            "INSERT INTO audit_log (user_id, action, entity, entity_id, detail, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, action, entity, str(entity_id), str(detail)[:1000], now()))

    def audit(self, limit=50):
        return self.conn.execute(
            "SELECT a.*, u.username FROM audit_log a LEFT JOIN app_user u USING (user_id) "
            "ORDER BY a.audit_id DESC LIMIT ?", (limit,)).fetchall()

    # ------------------------------------------------------------ alerts
    def open_alert(self, rule, level, message):
        """True when the alert is new (one open alert per rule)."""
        cur = self.conn.execute("INSERT INTO alert_event (rule, level, message, opened_at) VALUES (?, ?, ?, ?) "
                                "ON CONFLICT DO NOTHING", (rule, level, message, now()))
        return cur.rowcount == 1

    def close_alert(self, rule):
        cur = self.conn.execute("UPDATE alert_event SET closed_at = ? WHERE rule = ? AND closed_at IS NULL",
                                (now(), rule))
        return cur.rowcount == 1

    def alerts(self, only_open=False, limit=30):
        where = "WHERE closed_at IS NULL" if only_open else ""
        return self.conn.execute(f"SELECT * FROM alert_event {where} ORDER BY alert_id DESC LIMIT ?",
                                 (limit,)).fetchall()
