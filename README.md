# TopVision

Tennis session analysis from a single phone camera.

## Goals
1. Court mapping: detect court lines, map each frame to a top-down court view.
2. Ball and player tracking: follow the ball and players, detect bounces, call in or out.
3. Shot type and stats: classify forehand, backhand, serve, volley. Report shots per type, shots in, accuracy.
4. Live referee mode: stream the phone camera to a courtside laptop, track score, server, and in/out calls in real time.

## Setup
Record on a phone on a tall tripod, centered behind one baseline, all four court corners in frame.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Videos live outside the repo (default `~/tennisVideos`). Every stage processes frames one at a time so the same code runs on a live stream later.

## Step 1: court mapping
`topvision/court.py` finds the white court lines, fits a homography between image pixels and court meters, and maps any ground point to the court. `CourtTracker` keeps the fit current frame by frame and refits when the camera gets bumped.

```bash
python scripts/calibrate.py ~/tennisVideos/tenni3.MOV --start 600 --duration 20 --preview --out output/cal
```

Outputs: `overlay_*.jpg` (court lines drawn on the frame), `topdown_*.jpg` (bird's-eye view), `calibration.json`, and `preview.mp4`.

Known limit: with the camera at the current height, the far half of the court sits in a thin band behind the net, so far-side calls will be rough. A higher camera fixes this.
