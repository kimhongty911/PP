"""Staff accounts and their sessions."""
from ..database import now


class Users:
    def __init__(self, conn):
        self.conn = conn

    def by_name(self, username):
        return self.conn.execute("SELECT * FROM app_user WHERE username = ?", (username.strip(),)).fetchone()

    def all(self):
        return self.conn.execute("SELECT user_id, username, role, is_active, created_at FROM app_user "
                                 "ORDER BY username").fetchall()

    def add(self, username, password_hash, role):
        cur = self.conn.execute("INSERT INTO app_user (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
                                (username.strip(), password_hash, role, now()))
        return cur.lastrowid

    def set_password(self, user_id, password_hash):
        self.conn.execute("UPDATE app_user SET password_hash = ? WHERE user_id = ?", (password_hash, user_id))
        self.end_sessions_of(user_id)

    def set_active(self, user_id, active):
        self.conn.execute("UPDATE app_user SET is_active = ? WHERE user_id = ?", (int(active), user_id))
        if not active:
            self.end_sessions_of(user_id)

    def active_admins(self):
        return self.conn.execute("SELECT COUNT(*) FROM app_user WHERE role = 'admin' AND is_active = 1").fetchone()[0]

    # ------------------------------------------------------------ sessions
    def start_session(self, token_hash, user_id, csrf_token, expires_at):
        self.conn.execute("DELETE FROM user_session WHERE expires_at < ?", (now(),))
        self.conn.execute("INSERT INTO user_session VALUES (?, ?, ?, ?, ?)",
                          (token_hash, user_id, csrf_token, now(), expires_at))

    def session(self, token_hash):
        """The signed-in user of a valid session, else None."""
        return self.conn.execute(
            "SELECT u.user_id, u.username, u.role, s.csrf_token, s.expires_at FROM user_session s "
            "JOIN app_user u USING (user_id) WHERE s.token_hash = ? AND s.expires_at >= ? AND u.is_active = 1",
            (token_hash, now())).fetchone()

    def end_session(self, token_hash):
        self.conn.execute("DELETE FROM user_session WHERE token_hash = ?", (token_hash,))

    def end_sessions_of(self, user_id):
        self.conn.execute("DELETE FROM user_session WHERE user_id = ?", (user_id,))
