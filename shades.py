#!/usr/bin/env python3
"""
Shades - find made baskets in full-game basketball footage and clip them.

HOW IT WORKS (plain English)
----------------------------
1. We need to know where each hoop's rim is on screen, and which parts of the
   screen to ignore (the scorebug, browser UI, etc.). You set this up once with
   `--setup`, which opens a frame and lets you drag boxes with the mouse.
   (If you have a basketball YOLO model that detects rims, the hoops can be
   found automatically instead.)
2. We play through the video. Ignored areas are painted black, so the program
   never sees them. Around each hoop we cut out a square close-up and ask a YOLO
   model "where is the ball?". Zooming in like this helps, because from one
   camera the ball is tiny.
3. A made basket = the ball is seen ABOVE the rim, then shortly after it's seen
   BELOW the rim, and the line between those two points passes THROUGH the rim
   (not beside it).
4. For each make, ffmpeg cuts a clip from 6 s before to 2 s after, and we write
   a list of timestamps (plus a snapshot picture of each make) so you can check.

QUICK START
-----------
    python shades.py game.mov --setup     # once: draw hoop + ignore boxes
    python shades.py game.mov             # find baskets, write clips/

See README.md for details.
"""

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# Words that identify classes in a model's list of things it can detect.
BALL_WORDS = ("ball",)            # COCO calls it "sports ball"; custom models "ball"/"basketball"
RIM_WORDS = ("rim", "hoop", "basket")


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def fmt_time(seconds: float) -> str:
    """12.3456 -> '0:12.35'  (minutes:seconds, easy to find in a video player)"""
    m = int(seconds // 60)
    s = seconds - 60 * m
    return f"{m}:{s:05.2f}"


def parse_box(text: str):
    """'100,200,50,30' -> (100, 200, 50, 30)  meaning x, y, width, height."""
    parts = [int(round(float(p))) for p in text.replace(" ", "").split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
        raise argparse.ArgumentTypeError(f"box must be x,y,width,height - got '{text}'")
    return tuple(parts)


def pick_device():
    """Use the fastest hardware available: NVIDIA GPU, Apple Silicon GPU, or CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return 0
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def video_info(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    duration = n / fps if n else 0.0
    # ffprobe gives a more trustworthy duration for screen recordings
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, check=True).stdout.strip()
        duration = float(out)
    except Exception:
        pass
    return fps, n, w, h, duration


def read_frame_at(path: Path, seconds: float):
    duration = video_info(path)[4]
    if duration and seconds >= duration:
        seconds = duration / 2                       # video is shorter than asked: use the middle
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"Could not read a frame at {seconds}s from {path}")
    return frame


def blackout(frame, ignore_boxes):
    """Paint ignored regions (scorebug, browser bar...) black, in place."""
    for (x, y, w, h) in ignore_boxes:
        frame[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = 0
    return frame


# ----------------------------------------------------------------------------
# Settings: where the hoops are and what to ignore
# ----------------------------------------------------------------------------

def settings_path_for(video: Path) -> Path:
    return video.with_name(video.stem + "_shades_settings.json")


def load_settings(path: Path):
    if path.exists():
        data = json.loads(path.read_text())
        return ([tuple(b) for b in data.get("hoops", [])],
                [tuple(b) for b in data.get("ignore", [])])
    return [], []


def save_settings(path: Path, hoops, ignore):
    path.write_text(json.dumps({"hoops": [list(b) for b in hoops],
                                "ignore": [list(b) for b in ignore]}, indent=2))
    print(f"Saved settings to {path}")


def draw_boxes(frame, hoops, ignore):
    img = frame.copy()
    for (x, y, w, h) in ignore:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(img, "IGNORED", (x + 3, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    for i, (x, y, w, h) in enumerate(hoops):
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(img, f"HOOP {i + 1}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return img


def select_boxes(frame, title):
    """Let the user drag boxes on a frame. Returns a list of (x, y, w, h)."""
    # Big screen recordings may not fit on screen: show scaled, convert back.
    max_w, max_h = 1600, 900
    scale = min(1.0, max_w / frame.shape[1], max_h / frame.shape[0])
    shown = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
    print(f"\n{title}\n  Drag a box, press ENTER or SPACE to keep it, then draw the next one."
          "\n  When you're finished, press ESC.")
    boxes = cv2.selectROIs(title, shown, showCrosshair=False, fromCenter=False)
    cv2.destroyWindow(title)
    cv2.waitKey(1)
    return [tuple(int(round(v / scale)) for v in b) for b in boxes]


def run_setup(video: Path, at_seconds: float, settings_file: Path):
    frame = read_frame_at(video, at_seconds)
    try:
        hoops = select_boxes(frame, "Step 1 of 2: draw a TIGHT box around each RIM (the orange ring)")
        ignore = select_boxes(draw_boxes(frame, hoops, []),
                              "Step 2 of 2: draw boxes over the SCOREBUG and anything else to ignore")
    except cv2.error as e:
        sys.exit("Couldn't open a window for setup. Make sure you installed 'opencv-python' "
                 "(not the 'headless' version), or pass --hoop and --ignore boxes by hand.\n"
                 f"Details: {e}")
    if not hoops:
        sys.exit("No hoops drawn - nothing saved. Run --setup again.")
    save_settings(settings_file, hoops, ignore)
    return hoops, ignore


# ----------------------------------------------------------------------------
# The YOLO model
# ----------------------------------------------------------------------------

class Detector:
    def __init__(self, model_name, conf, imgsz):
        from ultralytics import YOLO   # imported here so --help works without it
        self.model = YOLO(model_name)
        self.conf = conf
        self.imgsz = imgsz
        self.device = pick_device()
        names = self.model.names
        self.ball_ids = [i for i, n in names.items() if any(w in n.lower() for w in BALL_WORDS)]
        self.rim_ids = [i for i, n in names.items() if any(w in n.lower() for w in RIM_WORDS)]
        if not self.ball_ids:
            sys.exit(f"Model {model_name} has no 'ball' class. Its classes are: {list(names.values())}")
        print(f"Model: {model_name}  |  ball class: {[names[i] for i in self.ball_ids]}"
              f"  |  rim class: {[names[i] for i in self.rim_ids] or 'none (hoops come from your settings)'}"
              f"  |  device: {self.device}")

    def detect(self, images, class_ids):
        """Run YOLO on a list of images. Returns, for each image, a list of
        (cx, cy, w, h, confidence, class_id) in that image's pixel coordinates."""
        results = self.model.predict(images, conf=self.conf, imgsz=self.imgsz, classes=class_ids,
                                     device=self.device, verbose=False)
        out = []
        for r in results:
            dets = []
            if r.boxes is not None and len(r.boxes):
                xywh = r.boxes.xywh.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                for (cx, cy, w, h), c, k in zip(xywh, confs, cls):
                    dets.append((float(cx), float(cy), float(w), float(h), float(c), int(k)))
            out.append(dets)
        return out


def auto_find_hoops(video: Path, det: Detector, ignore, samples=40):
    """With a model that knows rims: look at frames spread through the video and
    keep rim boxes that show up again and again in the same place."""
    fps, n, _, _, duration = video_info(video)
    cap = cv2.VideoCapture(str(video))
    found = []
    for i in range(samples):
        cap.set(cv2.CAP_PROP_POS_MSEC, (i + 0.5) / samples * duration * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        blackout(frame, ignore)
        for (cx, cy, w, h, c, k) in det.detect([frame], det.rim_ids)[0]:
            found.append((cx, cy, w, h))
    cap.release()
    # group boxes whose centres are close together
    groups = []
    for b in found:
        for g in groups:
            gx, gy = np.median([p[0] for p in g]), np.median([p[1] for p in g])
            if abs(b[0] - gx) < 2 * b[2] and abs(b[1] - gy) < 2 * b[3]:
                g.append(b)
                break
        else:
            groups.append([b])
    hoops = []
    for g in groups:
        if len(g) >= max(3, samples // 10):          # seen in enough frames = a real hoop
            cx, cy, w, h = np.median(np.array(g), axis=0)
            hoops.append((int(cx - w / 2), int(cy - h / 2), int(w), int(h)))
    return hoops


# ----------------------------------------------------------------------------
# The "did it go in?" logic for one hoop
# ----------------------------------------------------------------------------

@dataclass
class HoopTracker:
    rim: tuple                      # (x, y, w, h) of the rim in the full frame
    max_fall_time: float = 1.0      # seconds allowed between "above rim" and "below rim"
    cooldown: float = 3.0           # seconds before the same hoop can score again
    last_above: tuple = None        # (t, x, y) last time the ball was seen above the rim
    last_make: float = -1e9
    makes: list = field(default_factory=list)

    @property
    def geometry(self):
        x, y, w, h = self.rim
        return x, y, x + w, y + h, x + w / 2, y + h / 2, w

    def update(self, t, ball):
        """Feed one ball position (x, y in full-frame pixels) at time t, or None
        if no ball was found. Returns the time of a make, or None."""
        if ball is None:
            return None
        bx, by = ball
        x1, y1, x2, y2, cx, cy, w = self.geometry

        # ABOVE the rim and roughly over it -> remember it
        if by < y1 and abs(bx - cx) < 2.5 * w:
            self.last_above = (t, bx, by)
            return None

        # BELOW the rim -> did it just come down THROUGH the rim?
        if by > y2 and self.last_above is not None:
            ta, ax, ay = self.last_above
            self.last_above = None                      # one decision per drop
            if t - ta > self.max_fall_time:
                return None                             # too long ago: not the same drop
            if by > y2 + 3 * w:
                return None                             # way below: we missed the moment
            # where was the ball when it crossed the rim's height? (straight-line guess)
            frac = (cy - ay) / max(by - ay, 1e-6)
            x_cross = ax + (bx - ax) * frac
            t_cross = ta + (t - ta) * frac
            through_rim = (x1 - 0.1 * w) <= x_cross <= (x2 + 0.1 * w)
            under_rim = abs(bx - cx) <= 0.75 * w        # in the net, not bouncing away
            if through_rim and under_rim and t_cross - self.last_make > self.cooldown:
                self.last_make = t_cross
                self.makes.append(t_cross)
                return t_cross
        return None


def crop_window(rim, frame_w, frame_h, scale):
    """Square close-up around a rim, as (x0, y0, side)."""
    x, y, w, h = rim
    side = int(min(max(scale * max(w, h), 160), frame_w, frame_h))
    cx, cy = x + w / 2, y + h / 2
    x0 = int(min(max(cx - side / 2, 0), frame_w - side))
    y0 = int(min(max(cy - side * 0.45, 0), frame_h - side))   # a bit more room below for the net
    return x0, y0, side


def pick_ball(dets, rim, x0, y0, ignore, prev):
    """Choose the most believable ball among the detections in one close-up."""
    _, _, rw, rh = rim
    best, best_score = None, -1e9
    for (cx, cy, w, h, conf, _) in dets:
        fx, fy = cx + x0, cy + y0                       # close-up coords -> full frame
        size = max(w, h)
        if not (0.2 * rw <= size <= 1.3 * rw):          # a ball is about half a rim wide
            continue
        if any(ix <= fx <= ix + iw and iy <= fy <= iy + ih for (ix, iy, iw, ih) in ignore):
            continue
        score = conf
        if prev is not None:                            # prefer the one near the last ball
            score -= 0.3 * math.hypot(fx - prev[0], fy - prev[1]) / (4 * rw)
        if score > best_score:
            best, best_score = (fx, fy), score
    return best


# ----------------------------------------------------------------------------
# Main scan
# ----------------------------------------------------------------------------

def scan(video, det, hoops, ignore, analyze_fps, crop_scale, snapshot_dir):
    fps, n_frames, fw, fh, duration = video_info(video)
    step = max(1, round(fps / analyze_fps))
    print(f"Video: {fw}x{fh}, {fps:.2f} fps, {fmt_time(duration)} long. "
          f"Checking every {step} frame(s) (~{fps / step:.0f} per second).")

    trackers = [HoopTracker(rim=h) for h in hoops]
    windows = [crop_window(h, fw, fh, crop_scale) for h in hoops]
    prev_ball = [None] * len(hoops)
    prev_t = [-1e9] * len(hoops)
    found = []        # (time, hoop_number)

    cap = cv2.VideoCapture(str(video))
    idx, started, last_print = 0, time.time(), 0
    while True:
        if idx % step:
            if not cap.grab():                           # skip frame quickly
                break
            idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 or idx / fps   # this frame's time in seconds
        idx += 1
        blackout(frame, ignore)

        crops = [frame[y0:y0 + s, x0:x0 + s] for (x0, y0, s) in windows]
        all_dets = det.detect(crops, det.ball_ids)

        for i, (tr, (x0, y0, s), dets) in enumerate(zip(trackers, windows, all_dets)):
            prev = prev_ball[i] if t - prev_t[i] < 0.5 else None
            ball = pick_ball(dets, tr.rim, x0, y0, ignore, prev)
            if ball is not None:
                prev_ball[i], prev_t[i] = ball, t
            made_at = tr.update(t, ball)
            if made_at is not None:
                found.append((made_at, i + 1))
                print(f"  MADE BASKET at {fmt_time(made_at)}  (hoop {i + 1})")
                if snapshot_dir:
                    snap = draw_boxes(frame, hoops, [])
                    cv2.circle(snap, (int(ball[0]), int(ball[1])), 12, (0, 255, 255), 2)
                    cv2.putText(snap, f"{fmt_time(made_at)} hoop {i + 1}", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                    cv2.imwrite(str(snapshot_dir / f"basket_{len(found):02d}.jpg"), snap)

        if time.time() - last_print > 5:
            last_print = time.time()
            done = t / duration if duration else 0
            eta = (time.time() - started) / max(done, 1e-6) * (1 - done)
            print(f"  ...{done * 100:5.1f}% scanned ({fmt_time(t)}), about {eta / 60:.1f} min left")
    cap.release()
    found.sort()
    return found, duration


def cut_clips(video, makes, duration, out_dir, before, after):
    rows = []
    for n, (t, hoop) in enumerate(makes, 1):
        start = max(0.0, t - before)
        end = min(duration, t + after) if duration else t + after
        name = f"basket_{n:02d}_{int(t // 60):02d}m{int(t % 60):02d}s.mp4"
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-ss", f"{start:.3f}", "-i", str(video), "-t", f"{end - start:.3f}",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out_dir / name)]
        subprocess.run(cmd, check=True)
        rows.append({"basket": n, "hoop": hoop, "made_at": fmt_time(t), "made_at_seconds": round(t, 2),
                     "clip_start": fmt_time(start), "clip_end": fmt_time(end), "clip_file": name})
        print(f"  saved {name}")
    return rows


def write_lists(rows, out_dir, video):
    with open(out_dir / "timestamps.csv", "w", newline="") as f:
        fields = ["basket", "hoop", "made_at", "made_at_seconds", "clip_start", "clip_end", "clip_file"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    lines = [f"Made baskets found in {video.name}: {len(rows)}", "",
             "  #   made at    hoop   clip"]
    lines += [f"  {r['basket']:<3} {r['made_at']:<10} {r['hoop']:<6} {r['clip_file']}" for r in rows]
    (out_dir / "timestamps.txt").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Find made baskets in a game video and clip them.")
    p.add_argument("video", type=Path, help="the game video, e.g. game.mov")
    p.add_argument("--setup", action="store_true",
                   help="draw the hoop(s) and the areas to ignore on a frame, then save them")
    p.add_argument("--setup-time", type=float, default=30,
                   help="which second of the video to show during --setup (default 30)")
    p.add_argument("--hoop", type=parse_box, action="append", default=[],
                   help="rim box x,y,width,height (repeat for two hoops); overrides saved settings")
    p.add_argument("--ignore", type=parse_box, action="append", default=[],
                   help="area to ignore x,y,width,height, e.g. the scorebug (repeatable)")
    p.add_argument("--preview", action="store_true",
                   help="just save a picture showing the hoop and ignore boxes, then stop")
    p.add_argument("--model", default="yolo11s.pt",
                   help="YOLO model file. Default yolo11s.pt (downloads automatically). "
                        "A basketball model with a 'rim' class lets hoops be found automatically.")
    p.add_argument("--conf", type=float, default=0.15, help="lowest detection confidence to accept")
    p.add_argument("--imgsz", type=int, default=640, help="YOLO input size (smaller = faster, worse)")
    p.add_argument("--analyze-fps", type=float, default=30,
                   help="how many frames per second to check (lower = faster, may miss quick swishes)")
    p.add_argument("--zoom", type=float, default=7,
                   help="close-up size around each hoop, in rim-widths (default 7)")
    p.add_argument("--before", type=float, default=6, help="seconds before the basket (default 6)")
    p.add_argument("--after", type=float, default=2, help="seconds after the basket (default 2)")
    p.add_argument("--out", type=Path, default=Path("clips"), help="output folder (default clips)")
    args = p.parse_args()

    if not args.video.exists():
        sys.exit(f"Can't find {args.video}. Check the file name and the folder you're in.")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg isn't installed (or isn't on your PATH). See README.md.")

    settings_file = settings_path_for(args.video)
    if args.setup:
        run_setup(args.video, args.setup_time, settings_file)
        print("Setup done. Now run:  python shades.py", args.video)
        return

    hoops, ignore = load_settings(settings_file)
    if args.hoop:
        hoops = args.hoop
    if args.ignore:
        ignore = args.ignore

    if args.preview:
        img = draw_boxes(read_frame_at(args.video, args.setup_time), hoops, ignore)
        out = args.video.with_name(args.video.stem + "_shades_preview.jpg")
        cv2.imwrite(str(out), img)
        print(f"Saved {out} - open it and check the boxes are in the right places.")
        return

    det = Detector(args.model, args.conf, args.imgsz)
    if not hoops and det.rim_ids:
        print("No hoops in settings - looking for them with the model...")
        hoops = auto_find_hoops(args.video, det, ignore)
        print(f"Found {len(hoops)} hoop(s): {hoops}")
    if not hoops:
        sys.exit("I don't know where the hoop is. Run once with --setup to draw it:\n"
                 f"    python shades.py {args.video} --setup")
    if not ignore:
        print("Note: no ignore areas set - the scorebug isn't being blocked out. "
              "Use --setup to draw it.")

    args.out.mkdir(parents=True, exist_ok=True)
    snap_dir = args.out / "snapshots"
    snap_dir.mkdir(exist_ok=True)
    for old in list(args.out.glob("basket_*.mp4")) + list(snap_dir.glob("basket_*.jpg")):
        old.unlink()                                     # clear results from an earlier run

    print(f"Scanning {args.video} for made baskets at {len(hoops)} hoop(s)...")
    makes, duration = scan(args.video, det, hoops, ignore, args.analyze_fps, args.zoom, snap_dir)
    print(f"\nFound {len(makes)} made basket(s). Cutting clips...")
    rows = cut_clips(args.video, makes, duration, args.out, args.before, args.after)
    write_lists(rows, args.out, args.video)
    print(f"\nDone! {len(rows)} clip(s) in '{args.out}/'. "
          f"Check them against the video with '{args.out}/timestamps.txt'.")


if __name__ == "__main__":
    main()
