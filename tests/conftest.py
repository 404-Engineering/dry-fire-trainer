"""Shared test setup: no real display, no real sound, no real data folder."""

import os

# Must be set before anything imports pygame.
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``DRYFIRE_DATA_DIR`` at a fresh temporary folder and return it.

    Autouse, so no test can touch the real ``~/Library/Application Support``
    folder even if it forgets to ask for this fixture.
    """
    path = tmp_path / "dryfire-data"
    monkeypatch.setenv("DRYFIRE_DATA_DIR", str(path))
    return path
