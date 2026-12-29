# Dry-fire trainer: user guide

A Mac app for dry-fire pistol practice with a laser training cartridge. A target is shown full
screen on a monitor at its true apparent size. Each trigger pull flashes a red dot on the
screen; a webcam on a tripod sees the flash, the app works out where on the screen it landed,
scores it against the target and keeps a history. Everything stays on this Mac: no network,
no account.

## Safety, every time

- **Unloaded firearm only.** Remove the magazine, open the action, look and feel that the
  chamber is empty. Check the magazine is empty too.
- **No ammunition in the room.** Take all of it out before you start.
- **Laser training cartridge only.** Nothing else goes in the chamber.
- Never point the firearm at anything you would not shoot. Know what is behind the screen.
- If you stop, leave the room or are interrupted, do the whole check again.

The app shows this check on first run and will not open until you confirm it. It is also in
the menu (Safety check, key F).

## What you need

- A Mac with Python 3.12 and [uv](https://docs.astral.sh/uv/).
- A monitor (or TV) for the target.
- A Logitech C920 webcam (or another webcam; set its name in Settings) on a tripod.
- A red laser training cartridge for your pistol. Without one, everything can be tried in
  test mode (below).

## Setup

```
cd dry-fire-trainer
uv sync
uv run dryfire
```

**Camera permission.** macOS gives camera access to the program that starts the app, which is
the terminal. macOS asks the first time; if it was refused, allow it under System Settings,
Privacy & Security, Camera.

Options:

| Command | What it does |
|---|---|
| `uv run dryfire` | Full screen on the largest display (or the one remembered) |
| `uv run dryfire --display 1` | Full screen on display 1 (0 is usually the Mac's own screen); remembered together with that screen's pixel size, so it is found again if the displays are numbered differently next time (see "Using a TV") |
| `uv run dryfire --windowed` | A normal window, for looking around |
| `uv run dryfire --no-camera` | Mouse practice only, the camera is never opened |
| `uv run dryfire --fake-camera` | A synthetic camera: the whole chain runs with no hardware |
| `uv run dryfire --selftest 90 --out DIR` | Unattended check of the camera chain, with a moving and a jumping target (see below) |

## Where to put the camera

- On a tripod, behind you or beside you, off to one side (back and to the left works), so that
  you do not stand between it and the screen.
- The **whole lit screen** must be in the picture, with a little room around it. It should
  fill a good part of the picture: the larger it is, the more exact the hits.
- No lamp or window reflecting in the screen as the camera sees it. A darker room is better.
- Once calibrated, do not move the camera or the screen. If either moves, calibrate again
  (key C).

## First settings (menu, Settings)

Up/Down chooses a row, Left/Right changes it, Enter lets you type a value. Every change is
saved at once.

1. **Display size.** The app must know the physical size of the lit picture to draw the
   target at true size. Measure the lit width and height in mm (the picture, not the frame)
   and type them in, or type the diagonal in inches and the app works out both from the
   resolution. The size it starts with is a placeholder for a 27 inch monitor. The pixel size
   is always taken from the real screen. For a second screen (a TV), press N for a new
   display profile; each profile has its own size and its own calibration.
2. **Shooter distance from the screen**, in metres: from the muzzle position to the glass.
3. **Simulated range**: how far away the target should look. A 150 mm circle at a simulated
   7 m, shot from 3 m, is drawn 64 mm wide on the glass.
4. **Target.** If the target does not fit the screen at these distances, the app says so and
   gives the shortest simulated range that fits. (The silhouette needs about 6.7 m or more
   from 3 m on a 27 inch screen.) See "Targets" below.
5. **Camera**: the name is picked from the cameras found. Only that camera is ever opened; if
   it is missing the app says so, lists what it found, and offers mouse practice instead.

## Using a TV as the target screen

Works with the TV as the only display or next to the Mac's own screen.
A step-by-step guide for an Intel Mac with a TV (install, camera permission, camera
placement) is in [`intel-mac-tv-setup.md`](intel-mac-tv-setup.md).

1. **TV mode.** Set the TV's picture mode to **PC**, **Game** or **Just Scan** (names vary:
   "Screen fit", "1:1", "Full pixel", "Overscan off"). Turn off sharpening, motion smoothing and
   every picture "enhancer": they add delay and blur the spot. Turn on the TV's game/low-latency mode.
2. **Resolution.** Set the Mac to **1920x1080 (scaled)** for the TV. On an Intel Mac a 4K
   screen means every redraw is four times the pixels, which is heavier
   than the trainer needs and can slow the screen down. 1920x1080 is lighter and still sharp
   enough for a laser spot. 3840x2160 is still supported: the app takes the real pixel size of the
   screen and the lit width you enter, so sizes on the glass stay right in either mode. Keep the
   resolution 16:9 (the TV's own shape).
3. **Choose it.** Menu, Settings, "Screen to use" (Left/Right) or `uv run dryfire --display N`.
   The app remembers that screen by its pixel size; when the TV is unplugged, plugged in again or
   the numbering changes, it still finds the TV. If it is not connected the app uses the largest
   screen and says so on the menu. Choosing "automatic" goes back to the largest screen.
4. **Size.** In Settings, "Display profile": press N and name a new profile ("TV"), then
   Enter on "... or type the diagonal" and type the inches, or measure the lit picture with a tape
   measure and type "Lit width of the screen". For example, a 16:9 TV whose lit picture is 1219 mm
   (48 in) wide and 686 mm tall is a 55 in screen: type 55 (about 1218 x 685 mm). Each profile
   has its own calibration file, so the monitor and the TV never share one.
5. **Edge check (overscan).** In Settings press **E**. Nested frames marked 0 % to 10 % appear.
   If the outermost frames are cut off, the TV is cropping its picture: first try step 1 again.
   If some crop remains, find the outermost frame whose four sides you can all see and press
   Right until the setting shows its number. The app then keeps the calibration markers, moving targets and the
   fit check inside that strip. 0 % (the default) changes nothing. **Calibrate again** after you
   change it.
6. **Standing distance.** For a TV about 7 ft (2.134 m) from the shooter, set "Shooter distance
   from the screen" to 2.134 (the 3 m in the examples above is the default for a monitor). All
   built-in targets fit a 1219 mm wide picture (a 55 in TV) from there, with 5 % overscan on each side.
7. **Text size.** Menu text is capped at 44 px. On a 1219 mm wide TV that is about 14 mm tall in
   a 4K mode and about 28 mm in the 1920x1080 mode, fine from 2.134 m.
8. **TV off, input switched, Mac asleep.** Quitting the app first is simplest. If you do not, a
   training session pauses (nothing counts while paused) and, when the TV is back, the app opens
   full screen on it again and shows "Screen came back - press SPACE to resume"; Space settles the
   camera again and carries on, Esc ends the session (saved). The menu just comes back. Details and
   a check to do once with your TV: section 8 of
   [`intel-mac-tv-setup.md`](intel-mac-tv-setup.md).

## Targets

All are drawn at their real size for the simulated range. Scoring uses a bullet hole of the
diameter in Settings (9 mm to start with): a hole that touches a line gets the higher value.

| Target | Real size | Scoring |
|---|---|---|
| Bullseye (ISSF 25 m precision pistol) | Rings from 50 mm (10) to 500 mm (1), black centre 200 mm | 1 to 10 points; the inner ten shows as X |
| USPSA-style silhouette | 450 x 750 mm (about 18 x 30 in) | A 5, C 3, D 1 points |
| Circles 100, 150, 200 mm; square 150 mm; steel plates 8 and 12 in | As named | Hit or miss |
| Small circle (Jump mode only; Settings, Jump circle size) | 75 mm to start with, 20 to 300 mm | Hit or miss, with the distance from the centre |

Static and Moving use the target chosen in Settings. Jump uses the small circle unless
Settings, Jump target says "The target chosen above"; see "Moving and Jump modes".

**The silhouette is "USPSA-style", not an official target.** Its overall size, head and A
zones match the USPSA metric target. **The C and D zone boundaries are approximate**: they
were reconstructed and could not be confirmed against the rule book drawing. A hits are
dependable; treat a C or D near their shared line as either.

## Calibrate (menu, Calibrate, or key C)

The screen shows a pattern of 15 markers for about two seconds. The app finds them in the
camera picture and learns where the screen is. The result screen shows how many markers were
found, the error in screen pixels and in mm on the glass, and pass or fail in plain words,
with a picture of what the camera saw.

- A pass on a 27 inch 4K monitor at 3840x2160 is about 8 px or less (the first live check gave 5.4 px,
  about 1.5 mm).
- If it fails, the message says why: usually the whole screen is not in the picture, or there
  is glare on it. Move the camera and press C to try again.
- The calibration is saved for the display profile and loaded the next time. Training with the
  camera will not start without a calibration for this screen and camera size, and says why.
- C inside a training session calibrates again; the session carries on afterwards.

## A training session (menu, Start training)

Start training first asks how the target should behave: **S** Static (it stays in the middle),
**M** Moving or **J** Jump. The one used last time is marked and Enter takes it. Static is the
session described here; the other two are in "Moving and Jump modes" below.

The target is on a black background, dimmed a little. A camera session starts by setting the
camera up by itself, which takes three to five seconds:

1. The whole screen turns light grey for about two seconds. The camera sets its exposure on
   that, and the app locks exposure and focus there. (Left to settle on the dark training
   picture, the camera would brighten it until the white of the target is washed out, and a
   laser hit on washed-out white cannot be seen.)
2. The target comes back and the app measures how bright the camera sees it. If it is still
   too bright, the app draws the target darker, step by step, and remembers the value it
   ends with (Settings, Target brightness; never below 0.30).

Wait for "Camera settling" to go away before the first shot. If the camera still sees the
target too bright at the darkest setting, one line at the bottom says "screen too bright for
the camera": turn the monitor's own brightness down, or dim the room less. Hits on the black
parts are still seen. The same set-up runs again after a recalibration (C).

Each shot is marked at once with a cyan ring, with the zone and points at the top, and a
running tally (shots, hits, points, group size) for the string and for the session at the
top right. Every shot is saved as it happens, so nothing is lost if the app stops.

| Key | |
|---|---|
| Space or N | New string: clears the marks, same session |
| P | Moving mode: change the pattern (side to side, random drift) |
| + and - | Moving mode: faster, slower |
| C | Calibrate again |
| Esc | End the session and show the summary with the shot plot |
| F | Simulated flash at a random point (test mode) |
| A | Simulated flashes every 2 seconds, on and off (test mode) |
| Right click | Simulated flash at that point (test mode) |
| Left click | Place a shot with the mouse |

If the camera stops giving pictures in the middle of a session, the session is kept: press M
to carry on with the mouse or R to try the camera again.

## Moving and Jump modes

Safety is the same in every mode: unloaded firearm, no ammunition in the room, laser training
cartridge only.

**Choosing.** Menu, Start training, then one key:

| Key | Mode | What the target does |
|---|---|---|
| S | Static | Stays in the middle of the screen, as it always did |
| M | Moving | Keeps moving all the time |
| J | Jump | Sits on one spot, then jumps to another after a shot |
| Enter | | Starts the marked mode (the one used last time) |
| Esc | | Back to the menu |

The choice is remembered (Settings, Target movement). If the target is so large on this screen
that it has no room to move or jump, the choice screen says so and offers Static; a longer
simulated range makes the target smaller. The line under Jump names the target it will use
("small circle, 75 mm", or the chosen target's name).

**Moving.** The target travels side to side across the screen at the height of the centre, or
drifts at random and changes direction now and then. It never leaves the screen and stays out
of the edge strip the calibration markers use. Each shot is scored against **where the target
was at the moment of the flash**, not where it is when the app hears of the shot; the marks
travel with the target. Space or N starts a new string as before.

**Jump.** The target sits on a spot. After a shot the result stays on the old spot for a little
under a second, then the target appears somewhere else, well away from where it was. Under
"Jump after" it jumps after every shot (hit or miss), or only after 1 to 10 hits: then misses
do not count, and a small counter by the target ("2/3") shows how far along you are. A shot
fired just before a jump counts for the old spot, even if the app hears of it after the jump.

**The Jump target is a small circle.** Jump does not use the big target chosen in Settings: it
shows a small plain circle, **75 mm across** to start with. That is about a 3 inch dot at 7 m,
a common size for dot drills. Like every target it is drawn at its true apparent size for the
simulated range: 75 mm at a simulated 7 m, shot from 3 m, is 32 mm on the glass. Change the
size under Settings, Jump circle size (20 to 300 mm, Left/Right steps by 5, or type it); the
line at the bottom of Settings shows how large it will be on the glass. A small circle has far
more room to jump than the bullseye or the silhouette.

Each shot is a **hit or a miss** on the circle (a bullet hole that touches the edge is a hit,
1 point), and the screen says how far from the centre it landed, in mm at the simulated range:
"Shot 4: hit, 12 mm from the centre", "Shot 5: miss, 61 mm from the centre". With "Jump after"
set to a number of hits, the counter ("2/3") stands beside the circle, not on it.

To jump with the bullseye, the silhouette or any other target instead, set Settings, Jump
target to "The target chosen above". Static and Moving always use the chosen target. History
shows a small-circle session under the target name "Circle 75 mm" (with the size it had), and
its shot plot is drawn on that circle whatever the setting is later.

**Settings** (under Training):

| Row | |
|---|---|
| Target movement | Static, Moving or Jump: the mode marked on the choice screen |
| Jump after | Every shot, hit or miss; or 1 to 10 hits |
| Jump target | Small circle (to start with), or The target chosen above |
| Jump circle size | Real diameter of the small circle: 75 mm to start with, 20 to 300 mm |
| Movement pattern | Side to side, or Random drift |
| Movement speed | Slow 5 cm/s, Medium 10 cm/s, Fast 20 cm/s. Measured on the glass, so the same on the monitor and on the TV |
| Scoring delay | 35 ms to start with. See below |

**Keys inside a session.** As in a Static session, and in Moving also **P** (next pattern) and
**+** / **-** (faster / slower). The change is kept for the next session. A line at the top
left of the screen names the mode, pattern and speed.

**The scoring delay, and how exact a moving hit can be.** The camera sees a flash a little
after it happens: the screen takes time to show a picture and the camera takes time to deliver
one. In that time a moving target has moved on. The app keeps a record of where it drew the
target and scores each shot against the place the target had "Scoring delay" milliseconds
before the camera's time stamp. 35 ms is the value measured on a 27 inch 4K monitor and the C920 on
2026-12-09 with the self-test (median 36 ms over 66 flashes). Another screen or camera should
be measured the same way: the self-test prints the measured delay and the value to enter.

What cannot be removed is the spread around that value. The camera takes a picture only every
33 ms, so the flash is stamped anywhere from 8 to 56 ms late, a spread of about 48 ms (a
camera frame and a half at 30 frames a second). On the glass that is about **1 mm either way
at Slow, 2.5 mm at Medium and 5 mm at Fast**, along the direction of travel. A still or
jumping target does not have this limit.

**History.** The list has a Mode column ("static", "moving: side to side, 10 cm/s", "jump");
**M** steps the list through all, static, moving and jump, and the trends follow the same
choice, so that a moving session is not compared with a still one. A session's page shows its
mode, pattern and speed. Each saved shot also keeps where the target was. Sessions from before
these modes show as static.

**Test mode.** Mouse (`--no-camera`), simulated flashes (F, A, right click) and the fake
camera (`--fake-camera`) all work in Moving and Jump. A mouse click is scored against the
target as you see it; a simulated or fake-camera flash goes the whole way through the camera
and the scoring delay. With Jump's small circle, F and A draw the flash on the dark **beside**
the circle (within about one circle width of its edge), because a flash drawn on the bright
circle cannot be seen by the camera. Such a flash is a miss close to the circle: it shows that
flashes are detected and how far from the centre they are scored, and with "Jump after: every
shot" it makes the target jump. It cannot give a hit; for a hit use the cartridge, a laser
pointer, or a left click with `--fake-camera`.

**How smooth it was.** While the target moves the app times its frames itself, 60 a second.
After each Moving or Jump session it adds one line to `debug/frame_times.txt` in the data
folder: the middle time between frames (16.7 ms is right for 60 a second), the time 95 of 100
frames stayed under, the worst, and how many took over 25 ms.

## Test mode: trying it without the cartridge

- **Mouse.** `uv run dryfire --no-camera`, Start training, click on the target. Checks sizes,
  scoring and history.
- **Simulated flash.** In a camera session press F (or A, or right click). The app draws a red
  dot for a short time (Settings, Simulated flash length) and the real camera has to see it.
  The dot itself is never scored: only what the camera detected counts, and the screen shows
  how far the detection was from where the dot was drawn. This exercises camera, detection,
  calibration and scoring together.
  **Limit:** the monitor can only add red where the screen is dark, so a simulated flash on a
  lit part of the target is not seen. That is not a fault; the real laser adds its own light.
- **Laser pointer.** A red laser pointer blinked briefly at the screen is detected like the
  cartridge. Holding it on is correctly ignored (a spot lit longer than 0.4 s is not a shot).
- **Fake camera.** `uv run dryfire --fake-camera` runs the whole app on synthetic camera
  pictures; a left click is the "laser". Useful to learn the screens with no hardware.

Mouse, simulated and fake-camera sessions are saved as test sessions. History hides them
until you press X there.

## Camera test and tuning (menu, Camera test)

Shows what the camera sees with the detector's marks drawn in: the screen outline from the
calibration, a ring on every bright spot with its numbers, the reason when a spot is rejected,
live counters, and the last detections with strength and area. The border flashes green on
every detection.

| Key | |
|---|---|
| Left / Right | Sensitivity down / up: the first thing to try |
| Up / Down | Target brightness |
| V | Switch between the camera picture and the training picture |
| F, or click in the training picture | Simulated flash |
| B | Set exposure and target brightness the way a session does at its start |
| L | Lock or free exposure and focus by hand |
| S | Save the current debug picture as a PNG (data folder, `debug/`) |
| R | Start or stop recording a raw clip (data folder, `clips/`, at most 60 s) |
| X | Zero the counters |
| C | Calibrate |

**The screen must not be too bright.** The detector looks for a *rise* of red. Where the
camera already sees the screen as full white there is no room left to rise, and a flash there
is lost. A session takes care of this at its start (above), and B does the same here and
reports what it measured: the app aims for the brightest part of the target to read 150 to
190 of 255 in the camera. To look yourself, press V for the training picture and read
"brightest screen area": above about 200 the screen warns "screen too bright for the camera".
Then press B, or lower the target brightness (Down) or the monitor's own brightness.

**A target that moves or jumps is not a shot.** The detector recognises it as the picture
changing and does not count it. For that it needs the colour test on (Settings, Detection, Red
dominance above 0); with the colour test off, a moving camera session says so on the screen.

Two settings under Camera belong to this. "Lock exposure and focus in a session" (yes) and
"Set exposure on a grey reference picture" (yes). Leave both on unless the first-session checklist
says otherwise: with the reference off, exposure is locked on the dark training picture as
before, which is longer and brighter.

The detailed detection fields are in Settings under Detection (D puts them back to their
defaults). What to change for which problem is in `docs/first-cartridge-session.md`.

A recorded clip can be studied afterwards, with any settings, as often as needed:

```
uv run python -m dryfire.tools.replay "<clip>.avi" --out <folder for debug pictures>
uv run python -m dryfire.tools.replay "<clip>.avi" --params sensitivity=0.8
```

## History (menu, History)

The list of sessions, newest first. Enter opens a session's shot plot, T shows the trends over
time (hit rate, group size, points a shot), M steps through all, static, moving and jump
sessions (the Mode column says which each one is), X shows or hides test sessions, Del deletes
a session after asking, Esc goes back.

## Where the data lives

`~/Library/Application Support/DryFireTrainer/`

| File | |
|---|---|
| `settings.json` | All settings |
| `history.sqlite3` | Sessions and shots |
| `calibration-<display>.json` | One calibration for each display profile |
| `debug/`, `clips/` | Pictures and clips saved from the Camera test screen; `debug/frame_times.txt`, one line for each Moving or Jump session |

To start from scratch, quit the app and move that folder away. Positions are stored in real
millimetres on the target, so old sessions stay comparable when the screen changes.

## Self-test (for checking the set-up unattended)

```
uv run dryfire --selftest 90 --out <folder> --display 1
```

The number is the time limit in seconds. The whole test needs 90. `--stages basic` runs only
the first part (still target, 20 s is enough), `--stages motion` only the moving and jump
stages.

Opens full screen, shows the markers and calibrates, sets exposure and target brightness as a
session does (`selftest.txt` gives the brightness before and after, the target brightness
used, and whether the exposure lock was taken on the grey reference picture), waits through
a quiet interval (anything detected then is a false shot), then draws simulated flashes of 33,
66, 100 and 150 ms at known dark points across the screen. It writes `selftest.txt` (plain
words) and `selftest.json` (numbers) to the folder, with a few pictures: for each flash
whether it was detected, the position error in px and mm, double counts, false detections,
frames per second. It ends by itself inside the time limit. It does not touch the history, the
settings or the saved calibration. Add `--fake-camera` to run it with no hardware. Exit code 0:
the run completed (read the verdict line); 1: it could not run (the reason is in both files);
3: stopped at the time limit.

**The moving and jump stages.** After the still part the test moves the target side to side
(the silhouette at slow, medium and fast, the bullseye at medium and fast) and then lets it
jump. Each run first watches the target move with no flash, then draws flashes at known places
beside it. `selftest.txt` gives for each run:

- **False detections and whole-screen changes** while the target moved with no flash. Both
  should be 0: the moving target must not be taken for a shot.
- **Flashes detected**, and the **scoring error**: how far from the right place on the target
  each flash was scored, in mm (median / worst), and the same "without the correction", that
  is with no scoring delay. A few mm at Fast is the limit described under "Moving and Jump
  modes".
- For the jump stage: how many flashes were **scored against the right spot**. Flashes are
  drawn just after and just before a jump; every one should be right. The stage uses the Jump
  target as set (the small circle to start with) and says which target it was, how large it
  is on the glass and in the camera picture, and how bright the camera saw it. That brightness
  is measured on the circle itself; if the circle is too small in the camera picture for that
  (under 25 camera pixels), the report says so in capitals rather than give the whole screen's
  figure as the circle's. Flashes are drawn beside the circle, so they are misses by design.
- **Time between frames**: median (16.7 ms is right for 60 a second), the time 95 of 100
  frames stayed under, the worst, and how many took over 25 ms, with the part of the frame
  that took longest in those. Near the top, "Screen opened with" says how the display was
  opened and whether it waits for the screen's refresh (vsync). The app does not ask for that;
  it times the frames itself. Starting it with `DRYFIRE_VSYNC=1` in front of the command asks
  for it. That has not been tried on the real screen, and it changes the delay, so measure
  the scoring delay again if you use it.

**The measured scoring delay.** Near the end: "Measured scoring delay ... median N ms, from A
to B ms". The median is the value for Settings, Training, Scoring delay. The next line says
either that the setting matches ("leave it") or which value to set. The range from A to B is
the camera's own spread and cannot be tuned away. With `--fake-camera` the figures are those
of the synthetic camera and say nothing about the real one.

## Troubleshooting

| What you see | What to do |
|---|---|
| "No camera with ... in its name" | Check the USB cable. The message lists the cameras found; pick the right one in Settings. The app never switches to another camera by itself. |
| Camera permission refused | Allow the terminal you start the app from under System Settings, Privacy & Security, Camera. |
| "Calibration needed" | Press C. It is needed once for each display profile, and again after the camera, the screen or the camera resolution changes. |
| Calibration fails | The whole screen must be in the picture; remove glare; keep the camera still. |
| Shots are not detected | Camera test: press B and read what it reports; is the screen too bright? Then raise the sensitivity. See the first-session checklist. |
| "screen too bright for the camera" in a session | Turn the monitor's brightness down. Hits on the light parts of the target may be missed until it goes away. |
| The target has become too dark to see well | Settings, Target brightness: raise it. A session lowers it again only if the camera needs that; then turn the monitor down instead. |
| Hits are off by the same amount everywhere | Calibrate again. Check the camera did not move. |
| False shots while the target moves | Is "screen too bright for the camera" showing? Turn the monitor down. The colour test must be on (Settings, Detection, Red dominance above 0). Then run the self-test and look at its debug pictures of the moving target (`debug_moving_silhouette.png`, `debug_moving_bullseye.png`) for coloured lines on the target's edges: if there are any, report it as an issue. |
| Hits always ahead of a moving target, or always behind it | The scoring delay. Ahead (further along the way the target is going): lower Settings, Training, Scoring delay. Behind: raise it. Better, run the self-test and enter the delay it measured. Up to 5 mm either way at Fast, different from shot to shot, is the camera's limit and not a fault. |
| "Moving is not possible" on the choice screen | The target is too large on this screen to have room to move. Use a longer simulated range, or Static. |
| The moving target stutters | Read the last line of `debug/frame_times.txt` in the data folder, or the "Time between frames" lines of the self-test, and include them in an issue report. |
| The target looks the wrong size | Check the display size in mm and the shooter distance in Settings. |
| The app opened on the wrong screen | `uv run dryfire --display 0` (or 1), or Settings, Screen to use. |
| "does not fit the screen" | Use the longer simulated range the message gives, or stand closer. |

## Layout of the code

| Path | |
|---|---|
| `dryfire/app.py` | Window, screen stack, command line |
| `dryfire/ui/` | Screens (`screens.py`, `training.py`, `camera_screens.py`), session logic (`session.py`), capture thread (`pipeline.py`), exposure and target brightness set-up (`exposure.py`), settings rows (`settings_model.py`), self-test (`selftest.py`, and `selftest_motion.py` for the moving and jump stages), frame timing and opening the display (`pacing.py`), look (`theme.py`, `render.py`) |
| `dryfire/motion.py` | Moving and Jump modes: the paths (side to side, random drift), the speeds in mm a second, the jump spots and the jump rule, and the record of where the target was drawn, which scoring looks up |
| `dryfire/camera.py`, `calibration.py` | Opening the camera by name; marker calibration |
| `dryfire/detect.py`, `synth.py` | Flash detection; synthetic camera pictures for tests and fake mode |
| `dryfire/geometry.py`, `targets.py`, `scoring.py`, `stats.py` | True-size scaling, targets, scoring, group figures |
| `dryfire/history.py`, `history_view.py` | The SQLite history and its screens |
| `dryfire/types.py`, `config.py` | Shared data shapes; settings and the data folder |
| `dryfire/tools/` | `camcheck` (camera check), `record` and `replay` (clips for tuning) |
| `tests/` | `uv run pytest` runs everything with no camera and no window |
| `docs/first-cartridge-session.md` | Checklist for the first session with the real cartridge |

Checks: `uv run pytest -q` and `uv run ruff check .`
