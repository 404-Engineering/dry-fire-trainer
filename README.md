# Dry-fire trainer

A macOS app for dry-fire pistol practice with a red laser training cartridge. A target is
shown full screen on a monitor at its true apparent size for a simulated range. A webcam on a
tripod sees each laser flash, the app works out where on the screen it landed, scores it and
keeps a local history. Static, moving and jumping targets. No network, no account: everything
stays on the Mac.

**Status: complete.** The system is finished and has been used for training with the real
laser cartridge.

## Safety, every time

- **Unloaded firearm only.** Remove the magazine, open the action, look and feel that the
  chamber is empty. Check the magazine is empty too.
- **No ammunition in the room.** Take all of it out before you start.
- **Laser training cartridge only.** Nothing else goes in the chamber.
- Never point the firearm at anything you would not shoot. Know what is behind the screen.

The app shows this check on first run and will not open until you confirm it.

## Status

A personal project, working on one set-up (a 27 inch 4K monitor and a Logitech C920 webcam).
Calibration, detection, scoring and history are tested; the moving-target scoring delay was
measured on that one set-up only. The silhouette target is "USPSA-style": its C and D zone
boundaries are approximate. macOS only (the camera code uses AVFoundation). Use at your own
risk.

## Run

Needs a Mac with Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/404-Engineering/dry-fire-trainer.git
cd dry-fire-trainer
uv sync
uv run dryfire                 # full screen, real camera
uv run dryfire --fake-camera   # no hardware: a synthetic camera, click to "fire"
uv run dryfire --no-camera     # mouse practice only
```

macOS asks for camera permission for the terminal the first time; if refused, allow it under
System Settings, Privacy & Security, Camera.

### TV as the target screen, Intel Macs

A TV works as the target screen, alone or next to the Mac's own screen: pick it in Settings,
"Screen to use" (or `--display N`), set its size, and use the edge check if the TV crops its
picture. If the TV is turned off or switched to another input during a session, the session
pauses and resumes when the TV is back. Intel Macs are supported (pyobjc is pinned to 12.1 on
x86_64). Step by step: [docs/intel-mac-tv-setup.md](docs/intel-mac-tv-setup.md); details in the
user guide's "Using a TV as the target screen".

## Test

```
uv run pytest -q
uv run ruff check .
```

The tests need no camera and open no window.

## Configuration

There is no config file to edit by hand. Settings (display size, distances, target, camera
name, detection) are changed in the app's Settings screen and saved, with calibrations and the
history, in `~/Library/Application Support/DryFireTrainer/`. Set `DRYFIRE_DATA_DIR` to use
another folder.

## Documentation

- [docs/user-guide.md](docs/user-guide.md): full user guide (camera placement, calibration,
  modes, settings, using a TV, self-test, troubleshooting, code layout).
- [docs/intel-mac-tv-setup.md](docs/intel-mac-tv-setup.md): setting up an Intel Mac with a TV
  as the target screen.
- [docs/first-cartridge-session.md](docs/first-cartridge-session.md): checklist for the first
  session with a real cartridge and tuning detection.

## License

MIT, see [LICENSE](LICENSE).
