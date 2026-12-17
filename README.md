# Shades

Shades finds every made basket in full-game basketball footage and saves each one as its own short clip.

## What you need

- **Python 3.10 or newer**: https://www.python.org/downloads/
- **ffmpeg**, the tool that cuts the clips:
  - Mac: install [Homebrew](https://brew.sh), then run `brew install ffmpeg`
  - Windows: `winget install ffmpeg`
- The Python libraries. Open a terminal in this folder and run:

  ```bash
  pip install -r requirements.txt
  ```

## How to use it

Put `game.mov` in this folder, then:

**1. Show it where the hoops are and what to ignore (one time):**

```bash
python shades.py game.mov --setup
```

A window opens with a frame from the game.
- **Step 1:** Drag a tight box around each **rim** (the orange ring), not the whole backboard. Press ENTER after each box. Press ESC when you're done.
- **Step 2:** Drag a box over the **scorebug**, plus anything else that isn't the court: the browser bar, other overlays. Press ENTER after each box, then ESC.

This saves `game_shades_settings.json`. If no hoop is visible at 30 seconds in, add `--setup-time 120` to use a different moment.

**2. (Optional) Check your boxes:**

```bash
python shades.py game.mov --preview
```

This saves `game_shades_preview.jpg` with the hoops in green and the ignored areas in red.

**3. Find the baskets:**

```bash
python shades.py game.mov
```

The first run downloads the YOLO model, about 20 MB. A 9-minute game takes roughly 15–30 minutes on a laptop, and it prints progress as it goes.

## What you get, in `clips/`

- `basket_01_04m12s.mp4`, etc.: one clip per made basket, from 6 seconds before to 2 seconds after
- `timestamps.txt`: an easy-to-read list of when each basket happened, for checking against the video
- `timestamps.csv`: the same list, which opens in Excel or Google Sheets
- `snapshots/`: a picture of the moment each basket was counted

## How it decides a shot went in

1. The areas you marked to ignore are painted black, so the scorebug is never looked at.
2. For each hoop, it zooms in on a square around the rim and asks the YOLO model where the ball is.
3. A **make** means the ball was seen above the rim, then within 1 second it was seen below the rim, and the path between those two points went *through* the rim, not beside it. The same hoop can't count again for 3 seconds.

## Tuning

| Problem | Try |
|---|---|
| Too slow | `--analyze-fps 15`, or `--model yolo11n.pt` (faster but less accurate) |
| Missing baskets | `--conf 0.08` (accept less-sure ball sightings), or `--model yolo11m.pt` (slower but more accurate) |
| Counting misses as makes | `--conf 0.25`, and redraw the rim box tighter with `--setup` |
| Different clip length | `--before 8 --after 3` |

If you find a basketball YOLO model trained to detect rims, pass it with `--model my_model.pt`. You can then skip the hoop box in setup, because it finds the hoops by itself. You still need to mark the scorebug as ignored.
