# Intel Mac + TV setup

For an Intel Mac on macOS 15 or newer, a TV as the target screen, a Logitech C920 (or similar webcam)
on a tripod and the laser cartridge. Open Terminal and copy the commands one at a time.
No network is used by the app and there are no accounts.

## Safety, every time (same as the README)

- **Unloaded firearm only.** Magazine out, action open, look and feel that the chamber is empty.
- **No ammunition in the room.** Take all of it out before you start.
- **Laser training cartridge only.**
- **Safe backstop.** Know what is behind the TV. Never point at anything you would not shoot.
- Keep the camera, tripod and cables **out of the line between you and the TV**.
- If you stop, leave the room or are interrupted, do the whole check again.

## 1. Install uv and Python 3.12

These steps need no Homebrew, only Terminal.app, and nothing here needs sudo. Use the official standalone uv
installer. Save the script to a file, read it (it opens in the pager; press q to leave), then run that same file:

```
curl -LsSf -o ~/Downloads/uv-install.sh https://astral.sh/uv/install.sh
less ~/Downloads/uv-install.sh
UV_NO_MODIFY_PATH=1 sh ~/Downloads/uv-install.sh
export PATH="$HOME/.local/bin:$PATH"
```

`UV_NO_MODIFY_PATH=1` stops the installer editing your shell files; the `export` line makes `uv` work in this
window. In a new window run the `export` line again first (or add it to `~/.zshrc` yourself). Then:

```
uv --version
uv python install 3.12
```

## 2. Get the code and install it

```
git clone https://github.com/404-Engineering/dry-fire-trainer.git
```

Or download the code as a ZIP from the GitHub page and unpack it. Then:

```
cd dry-fire-trainer
uv sync
```

## 3. Check the camera modules load

```
uname -m
uv run python -c "import AVFoundation, CoreMedia, Quartz; print('ok')"
```

`uname -m` should print `x86_64`. The second command must print `ok`. The project pins pyobjc 12.1 on Intel
(13.x fails there with "Library not loaded: libswiftCoreMedia.dylib"), so this is solved; the command stays as a sanity check.
**If it fails:** copy the whole error text, do not change anything, and report it (see the end).
The app cannot use the camera until this works; `--no-camera` and `--fake-camera` still run.

## 4. Camera permission

macOS gives camera access to the program that starts the app, which is Terminal.

1. Start the app from Terminal with `uv run dryfire` (or the Camera test) once. macOS asks "Terminal would like to access the camera" the first time: click **OK**.
2. If you clicked Don't Allow, or no question appeared: System Settings > Privacy & Security > Camera,
   switch on Terminal, quit Terminal completely (Cmd+Q) and open it again.
3. To make macOS ask again from scratch: `tccutil reset Camera` (resets Camera permission for every app), then start the app again.

## 5. Connect the TV and set it up

1. Connect the TV by HDMI (adapter or dock if needed). Switch the TV to that input.
2. **TV picture mode:** PC, Game or Just Scan (also called Screen fit, 1:1, Overscan off). Turn off
   sharpening, motion smoothing and every "enhancer"; turn on game / low-latency mode.
3. **Mac display:** System Settings > Displays, pick the TV, choose **Scaled** and **1920x1080**
   (keep it 16:9). 1920x1080 is lighter for an Intel Mac than 4K.
4. **TV only or extended:** either works. Extended (next to the laptop screen) keeps the laptop usable;
   TV only is simpler. Do not use mirroring.
5. Start the app: `uv run dryfire`. Menu, Settings, **Screen to use**: choose the TV (or `uv run dryfire --display 1`).
6. Size: Settings, **Display profile**, press **N**, name it "TV". Enter on "... or type the diagonal" and type
   the TV's diagonal in inches, for example **55** for a 55 in TV (a 55 in 16:9 picture is about 1218 x 685 mm).
   Alternatively measure the lit width of the picture and type it (in mm) in "Lit width of the screen".
   Do **not** type the picture width in inches as the diagonal.
7. **Shooter distance from the screen:** type yours in metres, from the muzzle to the glass (for example **2.134** for 7 ft).
8. **Edge check:** in Settings press **E**. If the outermost frames are cut off, the TV is cropping: re-check
   step 2. If some crop stays, press Right until the number is the outermost frame whose four sides you see.
9. **Calibrate** (menu, Calibrate, key C) once the camera is placed (next section). Calibrate again after any
   change to the overscan, the camera or the TV.

## 6. Where to put the camera

Goal: the whole lit picture in the camera picture with a little room round it, as large as possible.
The figures below are for a 55 in TV (lit picture W = 1219 mm wide, 686 mm tall); scale them for yours.

**The arithmetic.** The C920 is specified at 78 degrees diagonal. For a 16:9 picture that is about 70.4 degrees
across (2 x atan(tan 39 deg x 16 / 18.36) = 70.4 deg), so the picture is about 1.41 x D wide at distance D
(D = distance from the camera to the TV, straight on). To fill a share f of the width: D = W / (f x 1.41). For example 75 %: 1219 mm / (0.75 x 1.41) = 1153 mm.

| TV fills | Camera to TV, straight on | Millimetres per camera pixel (1280 px wide) |
|---|---|---|
| 60 % | 1.44 m | 1.6 |
| 70 % | 1.23 m | 1.4 |
| 80 % | 1.08 m | 1.2 |
| 90 % | 0.96 m | 1.1 |

Height is no problem: a 16:9 picture fits in height whenever the width does. If the camera sits **off to the side** the picture is
foreshortened (about cos of the angle) and D is longer, so it fills less. For example, 1.5 m from the TV
and 0.6 m to the side (22 degrees) fills about 50 %, 1.9 mm per pixel. These are estimates from a catalogue angle:
**the Camera test decides** (menu, Camera test: the whole TV with a little room all round, and the calibration must pass).

**Where.**
- **Never put the camera, tripod or cables forward of the muzzle, and keep the muzzle direction clear of the
  tripod, cables and people.** A laser cartridge is not a bullet, but the habit matters.
- Tripod **beside you and well off the line of fire** (about 0.5 to 0.8 m to one side of
  the line from you to the TV centre, and 1.2 to 1.6 m from the TV, never ahead of your muzzle). If that
  does not give a pass, try further back and to the side (the user guide's "back and to the left", about 2 m), which
  fills less of the picture (about 40 %, 2.3 mm per pixel) but is easier on the room.
- Height: about the TV's middle, tilted so the picture is centred. Level the tripod.
- Keep the angle off the TV's centre line under about 30 degrees; a steep angle makes the far edge small.
- **Glare:** no lamp, window or bright wall visible as a reflection in the TV from the camera's place. Look at
  the Camera test picture, not the room. Close curtains on windows facing the TV; switch off lamps beside or behind the camera.
- **Room lights:** a dim room is better; leave enough light to move safely. Avoid light that flickers (LED dimmers).
- Once calibrated, do not move the camera or the TV. If either moves, press C again.

## 7. Check the install, then the safety check

```
uv run dryfire --selftest 90 --fake-camera --out ~/Desktop/dryfire-selftest
```

It runs the whole chain with no hardware. Read `selftest.txt` in that folder: the verdict line should say it passed.
(With `--fake-camera` the timing figures say nothing about the real camera.) For the real camera, leave off `--fake-camera`
(`--display N` for the TV), after calibrating.

The first-run safety check stays as it is: the app shows it and will not open until you confirm.

## 8. When the TV is turned off, the input is switched, or the Mac sleeps

**The simplest habit: quit the app first** (Esc to end the session, then Q in the menu), and only then turn
the TV off or switch its input.

If you forget, the app takes care of it:

- **During a training session** the session **pauses**. Nothing counts while it is paused: no shots, no
  scores, no history entries. The shots before the pause are already saved.
  - While the TV is off or on another input the screen says **"Screen lost - the session is paused"**
    (you will not see it, which is fine).
  - When the TV is back the app opens full screen on it again by itself and shows
    **"Screen came back - press SPACE to resume"**. Press **Space** to carry on, or **Esc** to end the
    session. After Space the camera settles first, as at the start of a session ("Camera settling: wait a
    moment"); shoot when that note has gone.
  - If the Mac went to sleep (a big gap in time), you get the same "press SPACE" message. If the camera
    stopped while the Mac was asleep, Space opens it again; if that fails you get the usual camera
    message (M: carry on with the mouse, R: try the camera again).
  - If the TV comes back at another resolution, the session is ended (shots saved) and the app goes back to
    the menu, which says so. Calibrate again (C) for the new resolution, or set the TV back to 1920x1080.
    The same happens if the TV is gone and another screen is still connected: the app moves to that one.
- **In the menu or Settings** nothing pauses: the app just opens full screen on the TV again when it comes
  back.
- If the TV never comes back the app keeps waiting quietly. With the keyboard you can still press Esc
  (ends the session, saved) and then Q.

The app finds the TV again by its pixel size (the same way it remembers the screen at start-up). If a
second screen of the same pixel size is connected, the app cannot tell them apart, so it will not notice the
TV going away. Nothing here changes the Mac's power or sleep settings.

### Checking it with your TV (optional, once)

1. Start the app (`uv run dryfire`), start a camera session (T, Static) and fire two or three shots so
   that the screen shows a score.
2. Turn the TV off with its remote and wait about **20 seconds**.
3. Turn the TV on again (same input). Within a few seconds the app should be full screen on the TV
   with **"Screen came back - press SPACE to resume"**, and the session tally should be the same as before.
4. Press Space. "Camera settling" shows, then goes. Check that **no extra shot or score appeared** from the
   TV turning off and on. Fire one shot: it counts as normal.
   If no "Screen lost" message appeared at step 2, macOS kept the TV listed: note it, and note whether a stray
   shot or score appeared while the TV was off or when it came on.
5. Repeat with the TV's **input switch** (to another input for ~20 s and back) instead of the power button.
6. Lid closed (laptops): do the same with the Mac's lid closed and an external keyboard. If the Mac goes to sleep
   when the TV is off, wake it with a key other than Space once the TV is on again; you should see
   the same "press SPACE" message.
7. Esc, then look in History: the session has only the shots you fired on purpose.

Putting the Mac to sleep on purpose (Apple menu > Sleep) is **not** part of this check; do it only if you
want to. The app never changes the Mac's power settings.

## If something goes wrong

- **`uv: command not found`:** run `export PATH="$HOME/.local/bin:$PATH"`.
- **`uv sync` fails:** copy the error; make sure `uname -m` and `uv python list` show Python 3.12.
- **Import check fails (step 3):** report it, with the error text. Do not edit files.
- **No camera or "permission refused":** step 4; check the USB cable; the app lists the cameras it found.
- **Calibration fails:** whole TV must be in the picture; remove glare; keep the camera still; check the TV is in PC/Game mode.
- **TV picture cut off:** edge check (step 5.8).
- **Screen is slow or jerky:** keep the TV at 1920x1080; close other programs.
- **Wrong screen or wrong size:** Settings, Screen to use; Display profile; Shooter distance.
- More in the Troubleshooting table of the [user guide](user-guide.md).

## Reporting a problem

If something does not work, open an issue on the GitHub project with:

1. macOS version (Apple menu > About This Mac) and `uname -m` output.
2. The result of the import check (step 3): `ok` or the error text.
3. The selftest result (the verdict line of `selftest.txt`).
4. The Camera test result: does the whole TV fit, the calibration pass/fail with its error in px, and where the tripod stood (distance, side).
5. Anything the edge check showed (overscan percent).
6. For the TV-off check (section 8): what you saw at step 3 (message, full screen or not, how long it took), and whether any stray shot appeared at step 4.
