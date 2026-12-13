"""Court detection and mapping.

Finds the tennis court lines in a frame from a fixed camera behind one
baseline, and computes a homography between image pixels and court
coordinates in meters.

Court coordinates: origin at the center of the net, x to the right of the
camera, y toward the camera. The near baseline sits at y = +11.885, the far
baseline at y = -11.885.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# ITF dimensions in meters
HALF_LENGTH = 23.77 / 2          # 11.885
HALF_DOUBLES = 10.97 / 2         # 5.485
HALF_SINGLES = 8.23 / 2          # 4.115
SERVICE_Y = 6.40                 # service line distance from net

# Model lines as ((x1, y1), (x2, y2)) in court meters
MODEL_LINES = {
    "far_baseline": ((-HALF_DOUBLES, -HALF_LENGTH), (HALF_DOUBLES, -HALF_LENGTH)),
    "far_service": ((-HALF_SINGLES, -SERVICE_Y), (HALF_SINGLES, -SERVICE_Y)),
    "near_service": ((-HALF_SINGLES, SERVICE_Y), (HALF_SINGLES, SERVICE_Y)),
    "near_baseline": ((-HALF_DOUBLES, HALF_LENGTH), (HALF_DOUBLES, HALF_LENGTH)),
    "left_doubles": ((-HALF_DOUBLES, -HALF_LENGTH), (-HALF_DOUBLES, HALF_LENGTH)),
    "left_singles": ((-HALF_SINGLES, -HALF_LENGTH), (-HALF_SINGLES, HALF_LENGTH)),
    "center_service": ((0.0, -SERVICE_Y), (0.0, SERVICE_Y)),
    "right_singles": ((HALF_SINGLES, -HALF_LENGTH), (HALF_SINGLES, HALF_LENGTH)),
    "right_doubles": ((HALF_DOUBLES, -HALF_LENGTH), (HALF_DOUBLES, HALF_LENGTH)),
}
# Model lines in court order, used to pair with detected lines.
# Horizontal lines as y values, ordered far to near.
MODEL_H = [-HALF_LENGTH, -SERVICE_Y, SERVICE_Y, HALF_LENGTH]
# Vertical lines that run the full court length, as x values, left to right.
MODEL_V = [-HALF_DOUBLES, -HALF_SINGLES, HALF_SINGLES, HALF_DOUBLES]


def _sample_model_points(step: float = 0.25) -> np.ndarray:
    pts = []
    for (x1, y1), (x2, y2) in MODEL_LINES.values():
        n = max(2, int(np.hypot(x2 - x1, y2 - y1) / step))
        t = np.linspace(0, 1, n)
        pts.append(np.stack([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t], axis=1))
    return np.concatenate(pts).astype(np.float32)


MODEL_POINTS = _sample_model_points()
# With the camera behind one baseline, the far half is squeezed behind the net
# and the white net tape looks like a court line. Score fits on the near half.
SCORE_POINTS = MODEL_POINTS[MODEL_POINTS[:, 1] >= 0]


# ---------------------------------------------------------------- detection

def line_mask(frame: np.ndarray, ground_top: int | None = None) -> np.ndarray:
    """Binary mask of thin bright, low-saturation pixels (painted lines)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    mask = ((tophat > 40) & (sat < 90)).astype(np.uint8) * 255
    if ground_top is not None:
        mask[:ground_top] = 0
    return mask


@dataclass
class Line:
    """Infinite line a*x + b*y = c with (a, b) unit normal."""
    a: float
    b: float
    c: float
    length: float  # total supporting segment length in pixels

    @property
    def angle(self) -> float:
        """Direction angle in degrees, 0 = horizontal, in (-90, 90]."""
        ang = np.degrees(np.arctan2(self.a, -self.b))
        if ang <= -90:
            ang += 180
        if ang > 90:
            ang -= 180
        return ang

    def y_at(self, x: float) -> float:
        return (self.c - self.a * x) / self.b

    def x_at(self, y: float) -> float:
        return (self.c - self.b * y) / self.a

    def as_vec(self) -> np.ndarray:
        return np.array([self.a, self.b, -self.c])


def _segment_to_line(x1, y1, x2, y2) -> Line:
    dx, dy = x2 - x1, y2 - y1
    length = float(np.hypot(dx, dy))
    a, b = -dy / length, dx / length
    if b < 0 or (b == 0 and a < 0):
        a, b = -a, -b
    return Line(a, b, a * x1 + b * y1, length)


def detect_lines(mask: np.ndarray, min_len: int = 60) -> list[Line]:
    """Detect segments and merge near-collinear ones into infinite lines."""
    segs = cv2.HoughLinesP(mask, 1, np.pi / 720, 60, minLineLength=min_len, maxLineGap=20)
    if segs is None:
        return []
    lines = [_segment_to_line(*map(float, s)) for s in segs.reshape(-1, 4)]
    lines.sort(key=lambda l: -l.length)
    h, w = mask.shape
    merged: list[Line] = []
    for ln in lines:
        for m in merged:
            if abs(ln.angle - m.angle) >= 1.5:
                continue
            # compare positions at the image center so slight tilts merge too
            if abs(ln.angle) < 45:
                close = abs(ln.y_at(w / 2) - m.y_at(w / 2)) < 8
            else:
                close = abs(ln.x_at(h / 2) - m.x_at(h / 2)) < 8
            if close:
                m.length += ln.length
                break
        else:
            merged.append(Line(ln.a, ln.b, ln.c, ln.length))
    return merged


def _intersect(l1: Line, l2: Line) -> np.ndarray | None:
    p = np.cross(l1.as_vec(), l2.as_vec())
    if abs(p[2]) < 1e-9:
        return None
    return p[:2] / p[2]


# ---------------------------------------------------------------- fitting

@dataclass
class CourtCalibration:
    H: np.ndarray            # court meters -> image pixels
    score: float
    image_size: tuple[int, int]  # (width, height)

    @property
    def H_inv(self) -> np.ndarray:
        return np.linalg.inv(self.H)

    def to_image(self, pts_m: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_m, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def to_court(self, pts_px: np.ndarray) -> np.ndarray:
        """Map image points on the ground plane to court meters."""
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H_inv).reshape(-1, 2)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "H": self.H.tolist(), "score": self.score, "image_size": list(self.image_size),
        }, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "CourtCalibration":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["H"]), d["score"], tuple(d["image_size"]))


def _score(H: np.ndarray, dist: np.ndarray) -> float:
    """Score a homography by how well projected model lines sit on detected lines.

    dist is a distance transform of the line mask (pixels to nearest line pixel).
    """
    h, w = dist.shape
    pts = cv2.perspectiveTransform(SCORE_POINTS.reshape(-1, 1, 2), H).reshape(-1, 2)
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    if inside.sum() < 0.5 * len(pts):
        return -1.0
    # reject degenerate fits where the court collapses to a sliver
    corners = cv2.perspectiveTransform(np.array(
        [[[-HALF_DOUBLES, -HALF_LENGTH]], [[HALF_DOUBLES, -HALF_LENGTH]],
         [[HALF_DOUBLES, HALF_LENGTH]], [[-HALF_DOUBLES, HALF_LENGTH]]], np.float32), H)
    if cv2.contourArea(corners) < 0.03 * w * h:
        return -1.0
    p = pts[inside].astype(int)
    d = dist[p[:, 1], p[:, 0]]
    hit = d < 3
    # count distinct pixels so many model points piling onto one spot score once
    hit_cells = len(np.unique(p[hit] // 3, axis=0))
    miss_cells = len(np.unique(p[~hit] // 3, axis=0))
    # reward hits, penalize projected lines that land on empty ground
    return float(hit_cells - 0.5 * miss_cells) / len(pts)


def fit_court(frame: np.ndarray, ground_top: int | None = None,
              max_h: int = 10, max_v: int = 10) -> CourtCalibration | None:
    """Search line pairings for the homography that best explains the white lines."""
    h, w = frame.shape[:2]
    if ground_top is None:
        ground_top = int(h * 0.45)
    mask = line_mask(frame, ground_top)
    lines = detect_lines(mask)
    horiz = [l for l in lines if abs(l.angle) < 3][:max_h]
    steep = [l for l in lines if 12 < abs(l.angle) <= 90][:max_v]
    if len(horiz) < 2 or len(steep) < 2:
        return None
    # order horizontals top to bottom (far to near), steep lines left to right at bottom
    horiz.sort(key=lambda l: l.y_at(w / 2))
    steep.sort(key=lambda l: l.x_at(h))

    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    best: CourtCalibration | None = None
    for (i1, h1), (i2, h2) in itertools.combinations(enumerate(horiz), 2):
        for (j1, v1), (j2, v2) in itertools.combinations(enumerate(steep), 2):
            img_pts = [_intersect(h1, v1), _intersect(h1, v2), _intersect(h2, v1), _intersect(h2, v2)]
            if any(p is None for p in img_pts):
                continue
            img_pts = np.array(img_pts, dtype=np.float32)
            for my1, my2 in itertools.combinations(MODEL_H, 2):
                for mx1, mx2 in itertools.combinations(MODEL_V, 2):
                    mdl = np.array([[mx1, my1], [mx2, my1], [mx1, my2], [mx2, my2]], dtype=np.float32)
                    H = cv2.getPerspectiveTransform(mdl, img_pts)
                    s = _score(H, dist)
                    if best is None or s > best.score:
                        best = CourtCalibration(H, s, (w, h))
    if best is not None:
        best = _refine(best, dist)
    return best


def _refine(cal: CourtCalibration, dist: np.ndarray, iters: int = 3) -> CourtCalibration:
    """Pull projected model points onto nearby line pixels and refit."""
    h, w = dist.shape
    mask_pts = np.argwhere(dist == 0)[:, ::-1].astype(np.float32)  # (x, y)
    if len(mask_pts) == 0:
        return cal
    H = cal.H
    for _ in range(iters):
        proj = cv2.perspectiveTransform(SCORE_POINTS.reshape(-1, 1, 2), H).reshape(-1, 2)
        inside = (proj[:, 0] >= 0) & (proj[:, 0] < w) & (proj[:, 1] >= 0) & (proj[:, 1] < h)
        src, dst = [], []
        for m, p in zip(SCORE_POINTS[inside], proj[inside]):
            if dist[int(p[1]), int(p[0])] > 4:
                continue
            d2 = np.sum((mask_pts - p) ** 2, axis=1)
            k = int(np.argmin(d2))
            if d2[k] < 25:
                src.append(m)
                dst.append(mask_pts[k])
        if len(src) < 20:
            break
        H_new, _ = cv2.findHomography(np.array(src), np.array(dst), cv2.RANSAC, 3.0)
        if H_new is None:
            break
        H = H_new
    s = _score(H, dist)
    return CourtCalibration(H, s, cal.image_size) if s >= cal.score else cal


def calibrate_from_frames(frames: list[np.ndarray]) -> CourtCalibration | None:
    """Fit on several frames from a static camera and keep the best fit."""
    best = None
    for f in frames:
        cal = fit_court(f)
        if cal is not None and (best is None or cal.score > best.score):
            best = cal
    return best


# ---------------------------------------------------------------- helpers

def is_in(court_xy: np.ndarray, singles: bool = True, margin: float = 0.0) -> bool:
    """True when a bounce point (court meters) lands inside the court lines."""
    x, y = court_xy
    half_w = HALF_SINGLES if singles else HALF_DOUBLES
    return abs(x) <= half_w + margin and abs(y) <= HALF_LENGTH + margin


def draw_overlay(frame: np.ndarray, cal: CourtCalibration, color=(0, 0, 255)) -> np.ndarray:
    out = frame.copy()
    for (p1, p2) in MODEL_LINES.values():
        a, b = cal.to_image(np.array([p1, p2]))
        cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), color, 2, cv2.LINE_AA)
    return out


def topdown(frame: np.ndarray, cal: CourtCalibration, px_per_m: int = 30,
            pad_m: float = 3.0) -> np.ndarray:
    """Warp the frame to a top-down court view."""
    W = int((2 * HALF_DOUBLES + 2 * pad_m) * px_per_m)
    Hh = int((2 * HALF_LENGTH + 2 * pad_m) * px_per_m)
    # top-down pixels -> court meters -> image pixels
    S = np.array([[1 / px_per_m, 0, -(HALF_DOUBLES + pad_m)],
                  [0, 1 / px_per_m, -(HALF_LENGTH + pad_m)],
                  [0, 0, 1]])
    M = cal.H @ S
    view = cv2.warpPerspective(frame, M, (W, Hh), flags=cv2.WARP_INVERSE_MAP)
    for (p1, p2) in MODEL_LINES.values():
        a = ((p1[0] + HALF_DOUBLES + pad_m) * px_per_m, (p1[1] + HALF_LENGTH + pad_m) * px_per_m)
        b = ((p2[0] + HALF_DOUBLES + pad_m) * px_per_m, (p2[1] + HALF_LENGTH + pad_m) * px_per_m)
        cv2.line(view, tuple(map(int, a)), tuple(map(int, b)), (0, 0, 255), 1, cv2.LINE_AA)
    return view


class CourtTracker:
    """Keeps a court calibration current across a stream of frames.

    The phone camera stays mostly still but gets bumped or re-aimed between
    rallies. Each frame gets a cheap check of the current fit. A full refit runs
    when the fit degrades, and at most every `min_refit_s` seconds.
    """

    def __init__(self, check_every: int = 30, min_score: float = 0.6, min_refit_s: float = 2.0):
        self.cal: CourtCalibration | None = None
        self.check_every = check_every
        self.min_score = min_score
        self.min_refit_s = min_refit_s
        self._frame_idx = 0
        self._last_refit_t = -1e9
        self.refits: list[tuple[float, float]] = []  # (timestamp, score)

    def update(self, frame: np.ndarray, t: float) -> CourtCalibration | None:
        """Feed one frame with its timestamp in seconds. Returns the current calibration."""
        need = self.cal is None
        if not need and self._frame_idx % self.check_every == 0:
            mask = line_mask(frame, int(frame.shape[0] * 0.45))
            dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
            need = _score(self.cal.H, dist) < self.min_score
        if need and t - self._last_refit_t >= self.min_refit_s:
            self._last_refit_t = t
            cal = fit_court(frame)
            if cal is not None and (self.cal is None or cal.score >= self.min_score):
                self.cal = cal
                self.refits.append((t, cal.score))
        self._frame_idx += 1
        return self.cal
