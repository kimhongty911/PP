"""Is the shop system healthy? Counts requests, checks rules every few seconds, opens and closes alerts.

An alert is saved in the database, written to the log, shown at once on the staff pages, and sent to
CPF_ALERT_WEBHOOK_URL when that is set. When the problem is over, the alert closes by itself.
"""
import json
import logging
import shutil
import threading
import time
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass
from datetime import UTC, datetime

from .database import list_backups
from .repositories import Searches, System

log = logging.getLogger("backend.monitoring")


MACHINE_ROUTES = {"health", "ready", "metrics"}       # asked by programs; "ready" says 503 while the models load


class Metrics:
    """Numbers since the start (for /metrics) and the last requests (for the alert rules)."""

    def __init__(self, clock=time.time):
        self._clock, self._lock = clock, threading.Lock()
        self.started = clock()
        self.requests, self.seconds = Counter(), Counter()
        self._recent = deque(maxlen=5000)

    def observe(self, route, status, seconds):
        with self._lock:
            self.requests[(route, status)] += 1
            self.seconds[route] += seconds
            if route not in MACHINE_ROUTES:            # the alert rules look at people's requests only
                self._recent.append((self._clock(), route, status, seconds))

    def recent(self, minutes, route=None):
        """[(status, seconds)] of the last minutes."""
        since = self._clock() - 60 * minutes
        with self._lock:
            return [(s, d) for t, r, s, d in self._recent if t >= since and (route is None or r == route)]

    def uptime(self):
        return self._clock() - self.started

    def prometheus(self):
        """The text format that Prometheus and Grafana read."""
        with self._lock:
            requests, seconds = dict(self.requests), dict(self.seconds)
        lines = ["# HELP cpf_requests_total Requests by page and status.", "# TYPE cpf_requests_total counter"]
        lines += [f'cpf_requests_total{{route="{r}",status="{s}"}} {n}' for (r, s), n in sorted(requests.items())]
        lines += ["# HELP cpf_request_seconds_total Time spent by page.", "# TYPE cpf_request_seconds_total counter"]
        lines += [f'cpf_request_seconds_total{{route="{r}"}} {v:.4f}' for r, v in sorted(seconds.items())]
        lines += ["# TYPE cpf_uptime_seconds gauge", f"cpf_uptime_seconds {self.uptime():.0f}"]
        return "\n".join(lines) + "\n"


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else 0.0


# ---------------------------------------------------------------- the rules
@dataclass(frozen=True)
class Rule:
    name: str
    level: str                     # "warning" or "critical"
    check: object                  # function(app state) -> message, or None when all is well


def _errors(state):
    seen = state.metrics.recent(5)
    bad = sum(status >= 500 for status, _ in seen)
    if bad >= 3 and bad / len(seen) >= 0.05:
        return f"{bad} of the last {len(seen)} requests failed (5 minutes)."
    return None


def _slow(state):
    times = [d for status, d in state.metrics.recent(15, "photo search") if status < 400]
    p95 = percentile(times, 0.95)
    if len(times) >= 5 and p95 > 10:
        return f"Photo searches are slow: 95% take up to {p95:.0f} s (target 10 s)."
    return None


def _no_match(state):
    with state.db.reading() as conn:
        last = [r["status"] for r in Searches(conn).recent(50)]
    share = last.count("NO MATCH") / len(last) if last else 0
    if len(last) == 50 and share > 0.85:
        return f"{share:.0%} of the last 50 searches found nothing. Is the catalogue complete?"
    return None


def _models(state):
    missing = [name for name, ok in state.engines.ready().items() if not ok]
    if missing and state.metrics.uptime() > 300 and not state.settings.fake_models:
        return f"These models are still not loaded after 5 minutes: {', '.join(missing)}."
    return None


def _disk(state):
    free = shutil.disk_usage(state.settings.folder).free / 1e9
    return f"Only {free:.1f} GB of disk space left." if free < 1 else None


def backup_age_hours(folder):
    files = list_backups(folder)
    if not files:
        return None
    made = datetime.strptime("_".join(files[0].stem.split("_")[1:3]), "%Y%m%d_%H%M%S").replace(tzinfo=UTC)
    return (datetime.now(UTC) - made).total_seconds() / 3600


def _backup(state):
    hours, age = state.settings.backup_hours, backup_age_hours(state.settings.backup_dir)
    if hours and state.metrics.uptime() > 600 and (age is None or age > 2 * hours):
        return "There is no fresh backup of the database."
    return None


RULES = (Rule("errors", "critical", _errors), Rule("slow searches", "warning", _slow),
         Rule("many no match", "warning", _no_match), Rule("models not loaded", "critical", _models),
         Rule("disk almost full", "critical", _disk), Rule("old backup", "warning", _backup))


# ---------------------------------------------------------------- the watchdog
class Watchdog:
    """One small thread: makes the automatic backup and checks the rules."""

    def __init__(self, state, seconds=15, rules=RULES):
        self.state, self.seconds, self.rules = state, seconds, rules
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="watchdog", daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def _loop(self):
        while not self._stop.wait(self.seconds):
            try:
                self.run_once()
            except Exception:                                  # the watchdog itself must never die
                log.exception("watchdog round failed")

    def run_once(self):
        self.backup_when_due()
        for rule in self.rules:
            message = rule.check(self.state)
            with self.state.db.writing() as conn:
                changed = System(conn).open_alert(rule.name, rule.level, message) if message \
                    else System(conn).close_alert(rule.name)
            if changed:
                self._tell(rule, message)

    def backup_when_due(self):
        s, age = self.state.settings, backup_age_hours(self.state.settings.backup_dir)
        if s.backup_hours and (age is None or age >= s.backup_hours):
            file = self.state.db.backup(s.backup_dir, s.backups_kept)
            log.info("automatic backup made: %s", file.name)

    def _tell(self, rule, message):
        text = message or f"Solved: {rule.name}."
        log.log(logging.ERROR if message else logging.INFO, "alert %s: %s", rule.name, text)
        url = self.state.settings.alert_webhook_url
        if url.startswith("https://"):
            body = json.dumps({"rule": rule.name, "level": rule.level if message else "solved", "text": text}).encode()
            request = urllib.request.Request(url, body, {"Content-Type": "application/json"})  # noqa: S310
            try:
                urllib.request.urlopen(request, timeout=5).close()  # noqa: S310 (https only, set by the admin)
            except OSError as e:
                log.warning("alert could not be sent: %s", e)
