"""Run court detection over a video and save overlays and a preview clip.

Usage:
    python scripts/calibrate.py ~/tennisVideos/session.MOV --out output/session
    python scripts/calibrate.py video.MOV --start 600 --duration 30 --preview
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from topvision.court import CourtTracker, draw_overlay, topdown  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="output/calibration")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--duration", type=float, default=None, help="seconds to process")
    ap.add_argument("--step", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--preview", action="store_true", help="write an overlay preview video")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    end = None if args.duration is None else args.start + args.duration

    tracker = CourtTracker()
    writer = None
    snapshots = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if end is not None and t > end:
            break
        idx = int(round(t * fps))
        if idx % args.step:
            continue
        n_before = len(tracker.refits)
        cal = tracker.update(frame, t)
        if cal is None:
            continue
        if len(tracker.refits) > n_before and snapshots < 50:
            # save a snapshot each time the calibration changes
            cv2.imwrite(str(out / f"overlay_{t:07.1f}.jpg"), draw_overlay(frame, cal))
            cv2.imwrite(str(out / f"topdown_{t:07.1f}.jpg"), topdown(frame, cal))
            snapshots += 1
            print(f"t={t:7.1f}s  refit score={cal.score:.3f}")
        if args.preview:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps / args.step, (w, h))
            writer.write(draw_overlay(frame, cal))

    if writer is not None:
        writer.release()
    if tracker.cal is not None:
        tracker.cal.save(out / "calibration.json")
    (out / "refits.json").write_text(json.dumps(tracker.refits, indent=2))
    print(f"done: {len(tracker.refits)} calibrations, output in {out}")


if __name__ == "__main__":
    main()
