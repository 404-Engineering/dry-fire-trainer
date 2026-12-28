"""Where the trainer keeps its files, and loading and saving settings.

Everything lives in one local folder (``data_dir()``): ``settings.json``,
``history.sqlite3`` and ``calibration-<display name>.json``. Nothing leaves the Mac.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from dryfire.types import DisplayProfile, Settings, default_displays

DATA_DIR_ENV = "DRYFIRE_DATA_DIR"
DEFAULT_DATA_DIR = Path.home() / "Library" / "Application Support" / "DryFireTrainer"
SETTINGS_FILE = "settings.json"
HISTORY_FILE = "history.sqlite3"

DEFAULT_DISPLAYS: dict[str, DisplayProfile] = default_displays()
"""The default ``displays`` dict, for reference. Call ``default_displays()`` for a fresh copy."""


def data_dir() -> Path:
    """Return the data folder, creating it if needed.

    Default ``~/Library/Application Support/DryFireTrainer``; the environment
    variable ``DRYFIRE_DATA_DIR`` overrides it (tests use this).
    """
    override = os.environ.get(DATA_DIR_ENV)
    path = Path(override).expanduser() if override else DEFAULT_DATA_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_path() -> Path:
    """Return the path of ``settings.json`` in the data folder."""
    return data_dir() / SETTINGS_FILE


def history_path() -> Path:
    """Return the path of ``history.sqlite3`` in the data folder."""
    return data_dir() / HISTORY_FILE


def calibration_path(display_name: str) -> Path:
    """Return the path of ``calibration-<display name>.json`` in the data folder."""
    safe = "".join(c if c.isalnum() or c in "-_ ." else "_" for c in display_name).strip(". ")
    return data_dir() / f"calibration-{safe or 'display'}.json"


def load_settings() -> Settings:
    """Load settings, falling back to defaults for anything missing or unreadable.

    A missing file gives the defaults. Unknown keys are ignored and missing or
    wrongly typed keys take their defaults. A file that is not valid JSON is
    copied to ``settings.json.bad`` (so nothing is lost when the app next
    saves) and the defaults are returned.
    """
    path = settings_path()
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, IsADirectoryError):
        return Settings()
    except (OSError, UnicodeDecodeError):
        _keep_bad_copy(path)
        return Settings()
    try:
        data = json.loads(text)
    except ValueError:
        _keep_bad_copy(path)
        return Settings()
    return Settings.from_dict(data)


def save_settings(settings: Settings) -> None:
    """Write settings to ``settings.json``, replacing the old file in one step."""
    path = settings_path()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(settings.to_dict(), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _keep_bad_copy(path: Path) -> None:
    """Copy an unreadable settings file aside; never raise."""
    try:
        shutil.copyfile(path, path.with_name(path.name + ".bad"))
    except OSError:
        pass
