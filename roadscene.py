"""Road-scene checks for the Day 11 road-elements demo.

Four questions a lane model and a COCO detector cannot answer on their own,
each settled here from the picture itself:

  is this polyline a lane marking?   lane_evidence + lane_verdict
  what colour is its paint?          paint_colour
  is it dashed or solid?             paint_style
  where are the lights and signs?    class_boxes + merge_boxes, from a
                                     segmenter's traffic light / sign pixels

Everything is a pure function on arrays, so it is testable without a model.
The thresholds were MEASURED on 2026-11-20 against labels made by looking at
every one of the 40 lane lines the shipped demo drew on 12 road photos (a
dashcam set and the owner's own lots): 16 were real markings, 19 were not
(nine crosswalk edges, four kerbs, a turn arrow, the word SCHOOL, a van's
shadow, a verge, two specks) and 5 could not be called either way.

  rule                               wrong lines caught   real lines lost
  angle under 7 degrees (cross)              9                  0
  shorter than 0.012 of the diagonal         2                  0
  kerb: road on one side, not bright         3                  0
  no paint at all (share under 0.15)         1                  1 (a 12 px dash)
  weak paint (share 0.15 to 0.40), kept      4 flagged          0

So 15 of 19 wrong lines are dropped and the other 4 are kept but flagged, at
the cost of one tiny real dash. The margins are thin in two places and are
stated where the numbers live. Twelve photos are evidence, not a benchmark.
"""
import math

import cv2
import numpy as np

# A lane line runs towards the vanishing point; a stop line or crosswalk bar
# lies across the road. Wrong lines measured 0.0 to 6.3 degrees from
# horizontal, the shallowest real one (a highway's far-left edge line) 8.0.
CROSS_ANGLE = 7.0
# As a share of the image diagonal. Wrong specks: 0.008 and 0.009. Shortest
# real piece: 0.016.
MIN_LENGTH = 0.012
# A painted line has road on both sides, a kerb on one. Kerbs measured 0.00 to
# 0.03; real lines 0.70 to 1.00 except painted EDGE lines beside a barrier
# (0.37), which is why brightness decides the low cases: paint was 96 to 99
# brighter than the road beside it (L of 0-255), concrete kerb 16 to 31.
BOTH_SIDES = 0.5
KERB_CONTRAST = 40.0
# A sample counts as paint when it is this much brighter than the road beside.
PAINT_STEP = 20.0
# Share of the line that is paint. Real lines: 0.42 to 1.00 (dashed ones sit
# low because the gaps count), bar one 12 px dash at 0.00. Wrong lines that
# pass the rules above: 0.00, 0.15, 0.30, 0.35, 0.38. The gap between 0.38
# and 0.42 is the thin margin; lines in the weak band are kept and flagged
# rather than deleted for that reason.
NO_PAINT = 0.15
WEAK_PAINT = 0.40
# Yellow paint against the road beside it, on the b axis of Lab (0-255).
# Yellow lines measured +12 to +22, white ones -4 to +5. An ABSOLUTE yellow
# threshold was tried in the Day 11 lab and failed twice on faded and night
# paint; comparing inside the frame is what survives a change of lighting.
YELLOW_SHIFT = 8.5
# Dashed or solid, from the same per-sample paint flags: between a line's
# first and last painted sample, the share that is paint. MEASURED 2026-11-22
# on the 59 lines the demo kept on 28 road photos (the owner's 12 and the 16
# front-camera frames of the Day 11 lab), each judged by eye on a strip of
# the picture pulled straight under it: 26 solid, 15 dashed, 11 not lane lines
# and 7 unclear. The 12 dashed lines that show two or more dashes measured
# 0.29 to 0.66 and the 26 solid ones 0.77 to 1.00, so the cut sits between. A
# cut chosen on either half of the photos got every line of the other half
# right, and for the 17 lines the hand-made lab sample also labels, its style
# and the one judged here are the same.
#
# The gap closes when PAINT_STEP moves: at a step of 15 a dashed line reaches
# 0.81, and at 30 a solid one falls to 0.59. The two numbers go together.
DASHED_FILL = 0.72
# The other 3 dashed lines are a single dash each: one unbroken stretch of
# paint, which is also what a short solid line looks like. Nothing in the
# paint tells them apart, so a "solid" read off a stretch shorter than this
# share of the diagonal is passed on as not sure. The three single dashes
# measured 0.050 to 0.096 and five short solid lines 0.010 to 0.089; the
# shortest solid line over the mark was 0.125. A thin margin, and only a flag:
# all 21 solid reads it left alone were solid lines.
ONE_DASH = 0.11

VERDICTS = ("keep", "weak", "cross", "short", "edge", "nopaint")
REASONS = {
    "cross": "lies across the road (stop line or crosswalk edge), not a lane line",
    "short": "too short to be a marking",
    "edge": "road on one side only and not bright enough to be paint (a kerb or verge)",
    "nopaint": "no paint under the line",
    "weak": "weak paint evidence: check it or delete it",
}


def sample_line(pts, step=2.0):
    """Points every `step` px along a polyline, ends included."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    out = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = max(int(math.hypot(x1 - x0, y1 - y0) / step), 1)
        for k in range(n):
            t = k / float(n)
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    out.append((float(pts[-1][0]), float(pts[-1][1])))
    return np.array(out, dtype=np.float32)


def _across(pts, step=2.0):
    """Sample points and the unit normal at each."""
    s = sample_line(pts, step)
    d = np.gradient(s, axis=0) if len(s) > 1 else np.array([[1.0, 0.0]], np.float32)
    nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)
    nrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-6)
    return s, nrm


def lane_evidence(lab, road, pts, off_frac=0.012, reach=3):
    """What the picture says about one candidate lane line.

    `lab` is the frame in OpenCV Lab (uint8 or float), `road` a boolean mask
    of where road is believed to be, `pts` the polyline. Returns a dict:

      angle     degrees from horizontal of the line's end-to-end direction
      length    polyline length as a share of the image diagonal
      both      share of samples with road on BOTH sides, `off` px across
      painted   share of samples brighter than the road beside by PAINT_STEP
      contrast  median brightness step across all samples, None if no sample
                had road beside it
      shift     median yellow shift (b axis) of the painted samples, or None
      filled    share of paint between the first and last painted samples,
                which a dashed line's gaps bring down; None with no paint
      stretch   the length of that stretch as a share of the image
                diagonal; None with no paint

    The line's own brightness is the brightest pixel within `reach` px
    across it, because a model's line is rarely on the paint's centre.
    """
    lab = np.asarray(lab)
    H, W = road.shape[:2]
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    dx, dy = float(pts[-1][0] - pts[0][0]), float(pts[-1][1] - pts[0][1])
    ang = abs(math.degrees(math.atan2(dy, dx)))
    ang = min(ang, 180.0 - ang)
    length = float(sum(math.hypot(float(b[0] - a[0]), float(b[1] - a[1]))
                       for a, b in zip(pts[:-1], pts[1:])))
    off = max(5.0, W * off_frac)
    s, nrm = _across(pts)
    both, steps, at, shifts = 0, [], [], []
    for j, ((x, y), (nx, ny)) in enumerate(zip(s, nrm)):
        best = None
        for k in range(-reach, reach + 1):
            xa, ya = int(round(x + nx * k)), int(round(y + ny * k))
            if 0 <= xa < W and 0 <= ya < H:
                v = lab[ya, xa]
                if best is None or v[0] > best[0]:
                    best = v
        side = []
        for sgn in (-1, 1):
            xb, yb = int(round(x + nx * off * sgn)), int(round(y + ny * off * sgn))
            if 0 <= xb < W and 0 <= yb < H and road[yb, xb]:
                side.append(lab[yb, xb])
        both += len(side) == 2
        if best is not None and side:
            step = float(best[0]) - max(float(v[0]) for v in side)
            steps.append(step)
            at.append(j)
            if step > PAINT_STEP:
                shifts.append(float(best[2]) - float(np.median([float(v[2]) for v in side])))
    n = max(len(s), 1)
    filled = stretch = None
    fill = paint_fill([v > PAINT_STEP for v in steps])
    if fill:
        first, last, filled = fill
        along = np.diff(s[at[first]:at[last] + 1], axis=0)
        stretch = float(np.hypot(along[:, 0], along[:, 1]).sum()) / math.hypot(W, H)
    return {"angle": ang,
            "length": length / math.hypot(W, H),
            "both": both / float(n),
            "painted": sum(1 for v in steps if v > PAINT_STEP) / float(n),
            "contrast": float(np.median(steps)) if steps else None,
            "shift": float(np.median(shifts)) if shifts else None,
            "filled": filled,
            "stretch": stretch}


def paint_fill(painted):
    """Where the paint starts and stops in a run of per-sample flags, and how
    much of that stretch is paint: (first index, last index, share). None
    when no sample is painted. Pure."""
    hit = [i for i, p in enumerate(painted) if p]
    if not hit:
        return None
    return hit[0], hit[-1], len(hit) / float(hit[-1] - hit[0] + 1)


def lane_verdict(ev):
    """keep / weak / cross / short / edge / nopaint for one line's evidence."""
    if ev["angle"] < CROSS_ANGLE:
        return "cross"
    if ev["length"] < MIN_LENGTH:
        return "short"
    if ev["both"] < BOTH_SIDES and (ev["contrast"] is None
                                    or ev["contrast"] < KERB_CONTRAST):
        return "edge"
    if ev["painted"] < NO_PAINT:
        return "nopaint"
    if ev["painted"] < WEAK_PAINT:
        return "weak"
    return "keep"


def paint_colour(ev):
    """white / yellow / other from a line's evidence: the paint's yellow shift
    against the road beside it, never an absolute colour."""
    if ev.get("shift") is None:
        return "other"
    return "yellow" if ev["shift"] >= YELLOW_SHIFT else "white"


def paint_style(ev):
    """(style, sure) from a line's evidence: "dashed" or "solid", and whether
    the paint settles it. (None, False) when no paint was read.

    Dashed when paint fills less than DASHED_FILL of the stretch it covers. A
    solid read is not sure when that stretch is shorter than ONE_DASH, because
    it may be a single dash of a dashed line.
    """
    if not ev or ev.get("filled") is None:
        return None, False
    if ev["filled"] < DASHED_FILL:
        return "dashed", True
    return "solid", ev["stretch"] >= ONE_DASH


def class_boxes(sem, cls, min_side=6, min_px=12):
    """Connected regions of one class in a class map, as [x1, y1, x2, y2].

    A segmenter labels pixels, not objects, so two signs that touch come back
    as one box: the caller says so in its report. Regions smaller than
    `min_side` px on a side or `min_px` px in area are specks and are left out.
    """
    mask = (np.asarray(sem) == cls).astype(np.uint8)
    n, _cc, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if w >= min_side and h >= min_side and area >= min_px:
            out.append([float(x), float(y), float(x + w), float(y + h)])
    return out


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _holds_centre(a, b):
    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    return a[0] <= cx <= a[2] and a[1] <= cy <= a[3]


def same_object(a, b, thr=0.3):
    """Two boxes on one object: they overlap by `thr`, or one holds the
    other's centre (a detector's tight box inside a segmenter's loose one)."""
    return _iou(a, b) >= thr or _holds_centre(a, b) or _holds_centre(b, a)


def merge_boxes(primary, extra, thr=0.3):
    """`extra` boxes that are not already in `primary`. Pure.

    The primary list (the detector's) is never changed or reordered; this
    returns only the additions, so the caller can say where each box came
    from. An extra box also yields to an earlier extra box on the same object.
    """
    kept = []
    for b in extra:
        if any(same_object(a, b, thr) for a in primary):
            continue
        if any(same_object(a, b, thr) for a in kept):
            continue
        kept.append(b)
    return kept


def scale_boxes(boxes, sx, sy):
    """Boxes found on a resized copy, mapped back to the frame."""
    return [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in boxes]


# A sign box from one segmenter is drawn only when a second one calls at
# least this share of its sign pixels a sign too. MEASURED 2026-11-20 on 23
# sign boxes judged by eye (7 real signs, 3 unclear, and 13 that were not:
# shop signs, haze on a windscreen, a helmet, a lit text panel, a traffic
# light): the second
# model's agreement was either 0.00 to 0.02 or 0.66 to 1.00, nothing between.
# At 0.2 it keeps 4 of the 7 real signs and 2 of the 13 false ones (a
# McDonald's sign and a shop sign, which both models take for traffic signs),
# so precision goes from 35% to 67% and three real signs are lost to the
# report's "possible sign" list. The same test is NOT applied to lights: the
# second model saw only 2 of 8 real lights, so it would have cost six.
SIGN_AGREE = 0.2


def second_opinion(box, sem, other, cls):
    """Share of `cls` pixels inside a box that a second class map also calls
    `cls`. 0.0 when the first map has none there. Pure."""
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    mine = np.asarray(sem)[y1:y2, x1:x2] == cls
    n = int(mine.sum())
    if n == 0:
        return 0.0
    return float(((np.asarray(other)[y1:y2, x1:x2] == cls) & mine).sum()) / n
