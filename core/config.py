"""Application configuration, read from environment variables (or a .env file).

Nothing secret is hard-coded. Copy `.env.example` to `.env` and edit it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:  # python-dotenv is optional at runtime
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    database_url: str
    upload_dir: Path
    max_upload_mb: int
    currency_symbol: str
    app_password: str  # empty string = no login gate
    allowed_extensions: tuple[str, ...] = (".csv", ".xlsx")


def get_settings() -> Settings:
    default_db = f"sqlite:///{(BASE_DIR / 'data' / 'intellirca.db').as_posix()}"
    return Settings(
        database_url=os.getenv("DATABASE_URL", default_db),
        upload_dir=Path(os.getenv("UPLOAD_DIR", BASE_DIR / "uploads")),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "50")),
        currency_symbol=os.getenv("CURRENCY_SYMBOL", "₹"),
        app_password=os.getenv("APP_PASSWORD", ""),
    )
