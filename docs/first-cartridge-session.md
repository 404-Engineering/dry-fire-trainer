# First session with the real laser cartridge

Status: done. The first real-cartridge session has been completed and the system is in regular use for training.

This was the checklist for the first real-cartridge session, kept as a tuning guide. The
cartridge's flash length and brightness were not known before that session, so its aim was to
find out and to tune detection, not to score well. Allow twenty minutes.

## Before you start

1. **Safety check.** Unloaded firearm: magazine out, action open, look and feel that the
   chamber is empty. Magazine empty. **No ammunition in the room.** Only then put the laser
   cartridge in. Never point the firearm at anything you would not shoot.
2. Camera on the tripod, whole lit screen in its picture, no lamp reflecting in the screen.
   Dim the room if you can.
3. Start from a terminal that is allowed to use the camera: `cd dry-fire-trainer` then
   `uv run dryfire`.
4. Settings: check the display size in mm and the shooter distance (once).

## The test

5. **Calibrate** (C in the menu). It should pass with an error of about 8 px or less on
   a 27 inch 4K monitor. Press Enter.
6. **Open Camera test** (V in the menu). Press **B**: the screen turns grey for two seconds,
   then shows the target, and a green line reports "Exposure locked; target seen at ..., now
   ... of 255 with target brightness ...". The "now" figure should be 190 or less. If the
   line ends "Still too bright", turn the monitor's brightness down and press **B** again.
   Press **V** to go back to the camera picture. (A training session does the same by itself
   when it starts.)
7. **Fire five shots** at the screen, about two seconds apart, watching the camera picture.
   Each detection flashes a green border and adds a line under "Last detections" with its
   strength, area, rise, red and the number of frames it was lit. Spots that were seen but
   refused are listed under "Last rejected" with the reason.
8. Five shots, five detections, nothing in between: go to step 11. Otherwise use the table.

## What to change

Sensitivity (Left / Right in Camera test) is the first thing to try in every case. The other
fields are in Settings under Detection; D there puts them all back.

| What happens | Reason shown under "Last rejected" | Change |
|---|---|---|
| **No detections**, and nothing listed as rejected | none | Raise the sensitivity to 0.8, then 1.0. Still nothing: look for a red spot with a ring in the camera picture when you fire. No spot at all means the camera does not see a rise: lower the target brightness or the monitor brightness, and aim at a dark part of the screen to compare. |
| No detections | `not_red` | Lower Red dominance to 1.1; 0 turns the colour test off (Moving and Jump need it on). |
| No detections | `too_big` | The dot blooms in the camera. Lower the screen brightness and lock the exposure again (L twice). If needed raise Largest spot. |
| No detections | `too_small` | Lower Smallest spot to 1. |
| No detections | `too_long` | The cartridge stays lit a long time. Raise Longest flash (the number of frames is in the rejected line; set it a few above). |
| No detections, "screen changes" counts up at every shot | `global_change` | The flash lights the whole screen or the exposure jumps. Lock the exposure (L). |
| **Shots missed at random**, anywhere on the screen, and the "frames" figure of the ones seen is 1 | none | The flash may be shorter than the gap between two camera pictures. Exposure set on the grey reference picture is short, which leaves such a gap. In Settings set "Set exposure on a grey reference picture" to **no**, start a new session and compare. With it off, hits on the white of the target may be missed instead; aim at the black centre to compare, and note which was better. |
| **Shots missed only on the white** of the target, seen on the black | none | The camera sees the white too bright. Camera test, **B**; if it says "Still too bright", turn the monitor down. |
| **Double counts**: two detections for one pull | | Raise One shot per to 0.4 or 0.5 s. |
| **False shots** with no trigger pull | | Lower the sensitivity to 0.3. If they are tiny, raise Smallest spot. If their "red" figure is low, raise Red dominance above it. Look for a blinking light or a reflection inside the screen outline. |
| **Hits offset** by the same amount everywhere | | Not detection: calibrate again (C), and check that the camera has not moved. |
| Hits pulled to one side on some shots only | | A reflection of the dot in the glass. Lower the brightness so the dot does not clip; move the camera so the reflection falls elsewhere. |
| Hits wrong only when the flash is long | | Expected: the position is taken at the start of the flash on purpose. |

After a change, press **X** to zero the counters and fire five more.

## Record a clip for later tuning

9. In Camera test press **R**, fire five to ten shots about two seconds apart, press **R**
   again. The clip is saved in `~/Library/Application Support/DryFireTrainer/clips/` (the
   screen shows the full path). It can be replayed later with any settings:
   `uv run python -m dryfire.tools.replay "<clip>.avi" --out <folder>`.
10. Press **S** once just after a shot to save the debug picture as well (`debug/` in the same
    folder).

## A real session

11. Esc to the menu, **Start training**, then **S** for a still target. Wait until "Camera
    settling" has gone. Fire a string of five, check that each mark appears where you aimed,
    press Space for a new string, Esc to end. The session is in History.
12. **Moving and Jump.** Start training, **M**; press **-** until the line at the top left says
    5 cm/s (Slow). Fire a string of five at the moving target, Esc. Then Start training, **J**, and
    fire a few shots. Write down any false shots while the target moves or jumps, and whether
    the hits sit ahead of the moving target or behind it.

## Write down for tuning

- Flash length: the "frames" figure of a few detections (for example "2 frames").
- Brightness: their "rise" and "strength" figures, and "area".
- Detection rate: shots fired and shots detected, at which sensitivity.
- Double counts and false shots, if any, and which reason was shown for rejected spots.
- The line **B** reported in Camera test (target seen at, now, target brightness), and
  whether "Set exposure on a grey reference picture" was on or off.
- Calibration error (px and mm).
- Whether L reported exposure and focus as locked.
- Any setting you changed from its default, and where the clip is.
