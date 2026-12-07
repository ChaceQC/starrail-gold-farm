"""Shared paths and version for the source and packaged app."""

import os
import sys
import tomllib
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ["LOCALAPPDATA"]) / "starrail-gold-farm" if getattr(sys, "frozen", False) else APP_DIR
_PROJECT_CONFIG = tomllib.loads((APP_DIR / "pyproject.toml").read_text(encoding="utf-8"))
APP_VERSION = _PROJECT_CONFIG["project"]["version"]
USAGE_ENDPOINT = _PROJECT_CONFIG["tool"]["starrail-gold-farm"]["usage_endpoint"]
