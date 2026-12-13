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
