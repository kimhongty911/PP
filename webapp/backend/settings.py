"""Settings of one environment (dev, uat or prod).

Order: defaults here -> webapp/backend/environments/<env>.env -> real environment variables (CPF_...).
Every environment has its own port and its own folder webapp/var/<env>/ (database, backups, photos, logs),
so a test in UAT can never touch the PROD data.
"""
import os
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]           # the project folder
ENVIRONMENTS = ("dev", "uat", "prod")
PREFIX = "CPF_"


@dataclass(frozen=True)
class Settings:
    env: str = "dev"
    host: str = "127.0.0.1"             # this computer only; 0.0.0.0 = also phones on the same Wi-Fi
    port: int = 8001
    allowed_hosts: str = "*"            # host names, separated by commas
    var_dir: Path = ROOT / "webapp" / "var"
    listing_photos: Path = ROOT / "data" / "raw" / "amazon_photos"     # pictures of the catalogue (this laptop only)
    debug: bool = False
    log_level: str = "INFO"
    secure_cookies: bool = False        # True when the site runs behind HTTPS
    fake_models: bool = False           # True = small stand-in models (tests, first look at the pages)
    clip_tag: str = "vitl14"            # "vitl14" = best accuracy, "original" = ViT-B/32, faster
    max_upload_mb: int = 10
    photo_searches_per_minute: int = 20
    text_searches_per_minute: int = 60
    logins_per_minute: int = 5
    session_hours: int = 8
    backup_hours: int = 24              # 0 = no automatic backups
    backups_kept: int = 14
    alert_webhook_url: str = ""         # optional: alerts are also sent here (JSON POST)

    @property
    def folder(self) -> Path:
        return self.var_dir / self.env

    @property
    def db_path(self) -> Path:
        return self.folder / "parts.db"

    @property
    def backup_dir(self) -> Path:
        return self.folder / "backups"

    @property
    def photo_dir(self) -> Path:
        return self.folder / "photos"

    @property
    def log_path(self) -> Path:
        return self.folder / "logs" / "app.log"


def read_env_file(path):
    """KEY=value lines; empty lines and # comments are skipped."""
    values = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def _convert(text, kind):
    if kind is bool:
        return text.strip().lower() in ("1", "true", "yes", "on")
    return kind(text)


def load_settings(env=None, environ=None) -> Settings:
    environ = dict(os.environ if environ is None else environ)
    env = env or environ.get(PREFIX + "ENV", "dev")
    if env not in ENVIRONMENTS:
        raise ValueError(f"unknown environment {env!r}: use one of {', '.join(ENVIRONMENTS)}")
    file = Path(__file__).parent / "environments" / f"{env}.env"
    values = {**(read_env_file(file) if file.exists() else {}), **environ}
    chosen = {"env": env}
    for f in fields(Settings):
        key = PREFIX + f.name.upper()
        if f.name != "env" and key in values:
            chosen[f.name] = _convert(values[key], f.type)
    return Settings(**chosen)
