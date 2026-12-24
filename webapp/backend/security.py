"""Passwords, session tokens, rate limits and safe HTTP headers. Only Python's standard library."""
import base64
import hashlib
import hmac
import secrets
import threading
import time
from collections import defaultdict, deque

SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}
MIN_PASSWORD = 10
COMMON = {"password12", "password123", "1234567890", "qwertyuiop", "adminadmin", "0123456789", "iloveyou123"}

HEADERS = {
    # nothing from other websites, no inline scripts: a script put into a part name cannot run
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; object-src 'none'; "
                               "base-uri 'self'; form-action 'self'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": "geolocation=(), microphone=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}


# ---------------------------------------------------------------- passwords
def hash_password(password):
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, **SCRYPT)
    return f"scrypt${base64.b64encode(salt).decode()}${base64.b64encode(key).decode()}"


def check_password(password, stored):
    """Slow on purpose (scrypt), and it takes the same time for a wrong password."""
    try:
        _, salt, key = stored.split("$")
        salt, key = base64.b64decode(salt), base64.b64decode(key)
    except ValueError:
        return False
    return hmac.compare_digest(hashlib.scrypt(password.encode(), salt=salt, **SCRYPT), key)


# used when the user name does not exist, so the answer takes as long as for a real user
NO_USER_HASH = hash_password(secrets.token_urlsafe(16))


def password_problem(password, username=""):
    """Why a new password is too weak, or None."""
    if len(password) < MIN_PASSWORD:
        return f"Use at least {MIN_PASSWORD} characters."
    if password.lower() in COMMON or len(set(password)) < 5:
        return "This password is too easy to guess."
    if username and username.lower() in password.lower():
        return "The password must not contain the user name."
    return None


# ---------------------------------------------------------------- sessions
def new_token():
    return secrets.token_urlsafe(32)


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def same(a, b):
    return hmac.compare_digest(str(a or "").encode(), str(b or "").encode())


# ---------------------------------------------------------------- rate limits
class RateLimiter:
    """At most `limit` calls per minute for each key (for example "photo:192.168.1.7")."""

    def __init__(self, clock=time.monotonic, window=60.0):
        self._clock, self._window = clock, window
        self._calls, self._lock = defaultdict(deque), threading.Lock()

    def wait_time(self, key, limit):
        """0 when the call is allowed (and counted), else the seconds to wait."""
        with self._lock:
            t, calls = self._clock(), self._calls[key]
            while calls and calls[0] <= t - self._window:
                calls.popleft()
            if len(calls) >= limit:
                return max(1, round(calls[0] + self._window - t))
            calls.append(t)
            if len(self._calls) > 10_000:                      # forget old visitors
                self._calls = defaultdict(deque, {k: c for k, c in self._calls.items() if c})
            return 0


def same_origin(headers, host):
    """A form may only be sent from our own pages (protects against cross-site request forgery).
    Tools like curl send no Origin and carry no cookies, so they are fine."""
    site = headers.get("sec-fetch-site")
    if site and site not in ("same-origin", "none"):
        return False
    origin = headers.get("origin")
    return origin is None or origin.split("://")[-1] == host
