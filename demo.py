#!/usr/bin/env python3
"""Render one demo image per annotation type this tool produces.

    python demo.py             # all of them, into ./demos
    python demo.py --only 4    # just demo 4
    python demo.py --list      # what each demo is, without running anything

Every demo runs the REAL adapter on a REAL fixture and draws the shapes the
adapter actually emitted. Nothing here is a mock-up or a hand-drawn
illustration: if an adapter breaks, its demo breaks with it, which is the
only way a picture is worth anything as evidence.

The drawing code is deliberately separate from the adapters and reads only
the CVAT payload, so it doubles as a second reader of those shapes. A
convention that is wrong in the adapter and wrong the same way in the
renderer would still look right, which is why the shapes also go to a real
CVAT; but a renderer written against the payload alone catches the everyday
mistakes.
"""
import argparse
import hashlib
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import annotate as an  # noqa: E402
import cvatkit as ck  # noqa: E402
import pcd3d  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")
OUT = os.path.join(HERE, "demos")

PROBE = {n: i + 1 for i, n in enumerate(
    an.CITYSCAPES19 + an.BDD_DET + an.BDD_AREA + an.BDD_LANE)}
BACK = {v: k for k, v in PROBE.items()}


def colour(key):
    """A stable colour per label name, so one class looks the same throughout."""
    h = hashlib.sha1(str(key).encode()).digest()
    # Kept bright on purpose: a dark overlay on a night street shows nothing.
    return (60 + h[0] % 196, 60 + h[1] % 196, 60 + h[2] % 196)


class Args:
    """The namespace the adapters read. Defaults mirror the CLI's."""

    def __init__(self, task, model, **kw):
        self.task = task
        self.model = model
        self.conf = 0.25
        self.ensemble = []
        self.trust_weights = False
        self.wanted = None
        self.classes = None
        self.min_area = 200.0
        self.epsilon = an.DEFAULT_EPSILON
        self.ignore_bottom = 0.0
        self.hfov = 81.0
        self.max_subjects = 10
        self.hand_conf = an.DEFAULT_HAND_CONF
        self.kp_tol = 0.25
        self.iou_match = 0.5
        self.min_agreement = 0.0
        self.min_lane_pixels = 120
        self.lane_step = 12
        self.lane_label = None
        self.point_label = None
        self.tracker = "bytetrack.yaml"
        self.min_track_frames = 3
        self.track_gate = 90.0
        self.skeleton_label = "person"
        self.kp_conf = 0.5
        self.min_joints = an.DEFAULT_MIN_JOINTS
        self.corroborate_classes = an.csv_list(an.DEFAULT_CORROBORATE)
        self.strict_classes = []
        self.corroborate_model = "yolo11s.pt"
        self.corroborate_conf = 0.05
        self.recover_misses = True
        self.recover_model = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
        self.recover_conf = 0.25
        self.recover_min_share = 0.30
        self.joint_ids = None
        for k, v in kw.items():
            setattr(self, k, v)


def args_for(task, **kw):
    """Args for one task as a bare command line would resolve them: the
    registry's model unless one is named, and, for a task that is judged by
    default, the registry's judge unless an ensemble is named."""
    reg = an.load_registry()[task]
    a = Args(task, kw.pop("model", None) or reg["default_model"], **kw)
    if task in an.DEFAULT_JUDGED and "ensemble" not in kw:
        a.ensemble = an.default_judges(reg, a.model)
    return a


def frames_from(folder, limit=None):
    fs = sorted(ck.local_frames(os.path.join(FIX, folder)),
                key=lambda f: f["name"])
    for i, f in enumerate(fs):
        f["index"] = i
    return fs[:limit] if limit else fs


def bgr(frame):
    return np.array(frame["load"]())[:, :, ::-1].copy()


def banner(img, text, sub=""):
    """A caption bar, so an image still describes itself out of context."""
    h = 64 if sub else 44
    bar = np.zeros((h, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (255, 255, 255), 2, cv2.LINE_AA)
    if sub:
        cv2.putText(bar, sub, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (190, 190, 190), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def tag(img, pt, text, col):
    x, y = int(pt[0]), int(pt[1])
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    y = max(y, th + 4)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 6, y + 2), col, -1)
    cv2.putText(img, text, (x + 3, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 0, 0), 1, cv2.LINE_AA)


# ---------------------------------------------------------------- renderers

def draw_rect(img, s, name):
    col = colour(name)
    x1, y1, x2, y2 = (int(v) for v in s["points"])
    cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
    tag(img, (x1, y1), name, col)


def draw_polygon(img, s, name):
    col = colour(name)
    pts = np.array(s["points"], np.int32).reshape(-1, 2)
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], col)
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
    cv2.polylines(img, [pts], True, col, 2)
    tag(img, pts[pts[:, 1].argmin()], name, col)


def draw_polyline(img, s, name):
    col = colour(name)
    pts = np.array(s["points"], np.int32).reshape(-1, 2)
    cv2.polylines(img, [pts], False, col, 3)
    tag(img, pts[0], name, col)


def draw_points(img, s, name, radius=3):
    col = colour(name)
    pts = np.array(s["points"], np.float64).reshape(-1, 2)
    for p in pts:
        cv2.circle(img, (int(p[0]), int(p[1])), radius, col, -1)
    tag(img, pts[pts[:, 1].argmin()], "%s (%d pts)" % (name, len(pts)), col)


def draw_mask(img, s, name):
    col = colour(name)
    tight, left, top = ck.rle_decode(s["points"])
    h, w = tight.shape
    sub = img[top:top + h, left:left + w]
    if sub.shape[:2] != tight.shape:
        return
    paint = np.zeros_like(sub)
    paint[:] = col
    sub[tight] = cv2.addWeighted(sub, 0.45, paint, 0.55, 0)[tight]
    ys, xs = np.nonzero(tight)
    tag(img, (left + xs[0], top + ys[0]), name, col)


def draw_cuboid(img, s, name):
    """Eight projected corners. Uprights fl/fr/dr/dl, index 0 is the top."""
    col = colour(name)
    p = np.array(s["points"], np.float64).reshape(8, 2).astype(int)
    for a, b in ((0, 1), (2, 3), (4, 5), (6, 7)):          # the four uprights
        cv2.line(img, tuple(p[a]), tuple(p[b]), col, 2)
    for ring in ((0, 2, 4, 6), (1, 3, 5, 7)):              # top and bottom
        for i in range(4):
            cv2.line(img, tuple(p[ring[i]]), tuple(p[ring[(i + 1) % 4]]),
                     col, 2)
    tag(img, p[p[:, 1].argmin()], name, col)


def draw_skeleton(img, s, name):
    col = colour(name)
    pos, seen = {}, 0
    for j, e in enumerate(s["elements"]):
        if e.get("outside"):
            continue
        pos[j] = (int(e["points"][0]), int(e["points"][1]))
        seen += 1
    for a, b in an.COCO17_EDGES:
        if a in pos and b in pos:
            cv2.line(img, pos[a], pos[b], col, 2)
    for p in pos.values():
        cv2.circle(img, p, 4, (255, 255, 255), -1)
        cv2.circle(img, p, 3, col, -1)
    if pos:
        top = min(pos.values(), key=lambda q: q[1])
        tag(img, top, "%s  %d/%d joints" % (name, seen, len(an.COCO17)), col)


DRAW = {"rectangle": draw_rect, "polygon": draw_polygon,
        "polyline": draw_polyline, "points": draw_points,
        "mask": draw_mask, "cuboid": draw_cuboid, "skeleton": draw_skeleton}


def render_shapes(frame, shapes, shape_type, names=None):
    """Draw one frame's shapes. `names` maps label id -> name; the demos use
    their own fixed list (BACK), a real job passes its own labels."""
    img = bgr(frame)
    lookup = BACK if names is None else names
    mine = [s for s in shapes if s["frame"] == frame["index"]]
    # CVAT paints in z_order, later on top. Drawn in creation order, the seg
    # demo showed the road over the cars, which is not what the export makes.
    mine.sort(key=lambda s: s.get("z_order", 0))
    review = 0
    for s in mine:
        name = s.get("_name") or lookup.get(s["label_id"], "?")
        if s.get("score", 1.0) < 0.5:
            review += 1
            name += " REVIEW"
        DRAW[shape_type](img, s, name)
    if review:
        cv2.putText(img, "%d shape(s) scored for review (score < 0.5)" % review,
                    (12, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 165, 255), 2, cv2.LINE_AA)
    return img, len(mine)


# ------------------------------------------------------------------- demos

def demo_simple(task, folder, shape_type, pick=0, limit=None, **kw):
    """Run one adapter and draw its shapes on a single frame."""
    a = args_for(task, **kw)
    frames = frames_from(folder, limit)
    shapes, _ = an.ADAPTERS[task](frames, PROBE, a)
    img, n = render_shapes(frames[pick], shapes, shape_type)
    return img, n, len(shapes), a.model


def demo_tracking():
    """Four frames side by side, each identity in its own colour."""
    reg = an.load_registry()["tracking"]
    a = Args("tracking", reg["default_model"])
    frames = frames_from("panseq")
    tracks, _ = an.ADAPTERS["tracking"](frames, PROBE, a)
    tiles = []
    for idx in (0, 6, 13, 19):
        img = bgr(frames[idx])
        drawn = 0
        for tid, t in enumerate(tracks):
            for s in t["shapes"]:
                if s["frame"] != idx or s.get("outside"):
                    continue
                col = colour("track-%d" % tid)
                x1, y1, x2, y2 = (int(v) for v in s["points"])
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                tag(img, (x1, y1), "#%d" % tid, col)
                drawn += 1
        cv2.putText(img, "frame %d  (%d visible)" % (idx, drawn),
                    (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(img)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    return grid, len(tracks), len(tracks), a.model


def demo_pcd3d():
    """Top view of the bin, with the fitted pipes over the points."""
    pts = pcd3d.read_pcd(os.path.join(FIX, "touch.pcd"))
    with open(os.path.join(FIX, "touch.truth.json"), encoding="utf-8") as fh:
        truth = json.load(fh)
    boxes, _ = pcd3d.fit_boxes(pts, radius=truth["radius"])

    W, H = 900, 640
    lo = np.array([pts[:, 0].min(), pts[:, 1].min()])
    span = max(pts[:, 0].max() - lo[0], pts[:, 1].max() - lo[1])
    scale = (min(W, H) - 80) / span

    def to_px(x, y):
        return (int(40 + (x - lo[0]) * scale),
                int(H - 40 - (y - lo[1]) * scale))

    img = np.zeros((H, W, 3), np.uint8)
    kept, _, _ = pcd3d.remove_plane(pts)
    for p in pts:
        cv2.circle(img, to_px(p[0], p[1]), 1, (70, 70, 70), -1)
    for p in kept:
        cv2.circle(img, to_px(p[0], p[1]), 1, (165, 165, 165), -1)
    for i, b in enumerate(boxes):
        col = colour("pipe-%d" % i)
        axis = b["axis"] / np.linalg.norm(b["axis"])
        half = b["extents"][0] / 2.0
        a0, a1 = b["centre"] - axis * half, b["centre"] + axis * half
        cv2.line(img, to_px(a0[0], a0[1]), to_px(a1[0], a1[1]), col, 3)
        cv2.circle(img, to_px(b["centre"][0], b["centre"][1]), 5, col, -1)
        tag(img, to_px(a1[0], a1[1]),
            "pipe %d  %.0f mm" % (i, b["extents"][0] * 1000), col)
    cv2.putText(img, "top view: grey = whole cloud, bright = after floor removal",
                (16, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (200, 200, 200), 1, cv2.LINE_AA)
    return img, len(boxes), len(boxes), "classical fit, no network"


DEMOS = [
    (1, "bbox", "rectangle", "Object detection boxes",
     lambda: demo_simple("bbox", "segtest", "rectangle", pick=0)),
    (2, "tracking", "rectangle", "One identity held across 20 frames",
     demo_tracking),
    (3, "seg", "polygon", "Semantic segmentation as polygons",
     lambda: demo_simple("seg", "segtest", "polygon", pick=0)),
    (4, "segmask", "mask", "The same regions as exact masks",
     lambda: demo_simple("segmask", "segtest", "mask", pick=0)),
    (5, "drivable", "polygon", "Drivable area: ego lane vs alternatives",
     lambda: demo_simple("drivable", "dashclean", "polygon")),
    (6, "lane", "polyline", "Lane markings as polylines",
     lambda: demo_simple("lane", "dashclean", "polyline",
                         lane_label="lane/single white")),
    (7, "pose", "points", "Human pose as LOOSE POINTS, no limbs",
     lambda: demo_simple("pose", "mptest", "points", pick=0,
                         point_label="person")),
    (8, "skeleton", "skeleton", "The same pose as a skeleton, with limbs",
     lambda: demo_simple("skeleton", "mptest", "skeleton", pick=0)),
    (9, "face", "points", "Dense face landmarks",
     lambda: demo_simple("face", "mptest", "points", pick=3,
                         point_label="person")),
    (10, "hand", "points", "21 hand landmarks",
     lambda: demo_simple("hand", "mptest", "points", pick=0,
                         point_label="person")),
    (11, "cuboid3d", "cuboid", "Monocular 3D boxes projected to the image",
     lambda: demo_simple("cuboid3d", "dashclean", "cuboid",
                         ignore_bottom=0.10)),
    (12, "pcd3d", "-", "Point-cloud pipe fitting for bin picking",
     demo_pcd3d),
]


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", type=int, action="append",
                   help="render just this demo number; repeatable")
    p.add_argument("--list", action="store_true")
    p.add_argument("--out", default=OUT,
                   help="folder to write into (default demos/); a new folder "
                        "keeps earlier renders for comparison")
    a = p.parse_args()

    if a.list:
        for n, task, shape, note, _ in DEMOS:
            print("  %2d  %-10s %-9s %s" % (n, task, shape, note))
        return 0

    out_dir = a.out
    os.makedirs(out_dir, exist_ok=True)
    wanted = set(a.only) if a.only else {d[0] for d in DEMOS}
    made = []
    for n, task, shape, note, fn in DEMOS:
        if n not in wanted:
            continue
        print("\n=== demo %d: %s ===" % (n, task), file=sys.stderr)
        try:
            img, shown, total, model = fn()
        except Exception as e:                      # noqa: BLE001
            # One broken adapter must not stop the other eleven demos, and a
            # failure is reported rather than silently skipped.
            print("  FAILED: %s: %s" % (type(e).__name__, e), file=sys.stderr)
            made.append((n, task, None, "FAILED: %s" % type(e).__name__))
            continue
        img = banner(img, "DEMO %d  -  %s  (%s)" % (n, task, shape),
                     "%s  |  %d shown of %d  |  %s"
                     % (note, shown, total, model))
        path = os.path.join(out_dir, "demo%02d_%s.png" % (n, task))
        cv2.imwrite(path, img)
        made.append((n, task, path, "%d shown of %d" % (shown, total)))
        print("  wrote %s" % path, file=sys.stderr)

    print()
    print("%-4s %-10s %-24s %s" % ("#", "task", "result", "file"))
    for n, task, path, res in made:
        print("%-4d %-10s %-24s %s"
              % (n, task, res, os.path.basename(path) if path else "-"))
    return 0 if all(q for _, _, q, _ in made) else 1


if __name__ == "__main__":
    sys.exit(main())
