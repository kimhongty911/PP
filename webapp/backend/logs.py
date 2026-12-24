"""One JSON line per event, in webapp/var/<env>/logs/app.log (5 files of 2 MB) and on the screen."""
import json
import logging
import logging.handlers
from datetime import UTC, datetime

FIELDS = ("request_id", "method", "path", "status", "ms", "user")


class JsonLine(logging.Formatter):
    def format(self, record):
        entry = {"time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
                 "level": record.levelname, "logger": record.name, "message": record.getMessage()}
        entry |= {k: getattr(record, k) for k in FIELDS if hasattr(record, k)}
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def start_logging(settings):
    logger = logging.getLogger("backend")
    logger.setLevel(settings.log_level)
    for old in list(logger.handlers):
        logger.removeHandler(old)
        old.close()
    settings.log_path.parent.mkdir(parents=True, exist_ok=True)
    file = logging.handlers.RotatingFileHandler(settings.log_path, maxBytes=2_000_000, backupCount=4,
                                                encoding="utf-8")
    file.setFormatter(JsonLine())
    logger.addHandler(file)
    logger.propagate = False
    return logger
