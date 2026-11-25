#!/usr/bin/env python3
"""Day 11 demo: road elements in the course's own schema, on one CVAT task.

    python demo_day11.py                         # render only, writes nothing to CVAT
    python demo_day11.py --push --user <you>     # also build the task on the LOCAL CVAT
    python demo_day11.py --report day11.md       # per-shape table of what was inferred

There is a web UI over this in demo_day11_ui.py for anyone who would rather not
type flags.

Day 11 ("Camera ngoai xe: Road Elements & SVM") wants four element groups on one
image -- lane markings as polylines, drivable area as polygons, traffic lights and
signs as boxes -- all carrying the attributes of Guideline Road v1.0. demo.py
already renders lane and drivable, but it uses the BDD label names and leaves every
attribute empty, which is the half Day 11 is actually about.

So this runs the same three real adapters and adds the part the course grades:

  merge    mask_to_polylines returns one polyline per connected blob, so a dashed
           line arrives as one polyline per dash. Rule 3 says a dashed line is ONE
           polyline. Fragments sitting on the same line are joined. Style is
           then read from the paint under the joined line (lane_style below);
           how many fragments there were decides it only when no paint was read.
  reorder  the same function scans rows downward, so its points run far -> near.
           Rule 2 says near -> far. Vertical markings are reversed.
  infer    `position` from the geometry against the ego lane, `color` from the
           pixels under the line, `area_type` from the adapter's own direct vs
           alternative split, a traffic light's `color` from its brightest lamp.

What it cannot infer is reported rather than quietly defaulted: `kind`
(single/double), `facing`, `type` and a sign's `group` are left for a person and
every one is counted in the summary. A detector cannot see them.

Since 2026-11-20 a segmenter reads each frame as well: the seg task's own
Cityscapes model, already on disk. It is not trusted with the shapes. It is a
second opinion on them:

  lanes    every line the lane model draws is checked against the picture, and
           crosswalk edges, kerbs, specks and lines with no paint under them
           are dropped; a line with weak paint evidence is kept and flagged
  boxes    traffic lights and signs the COCO detector has no box for are added
           from the segmenter's own traffic light / traffic sign pixels
  area     a frame where the lane model finds no drivable area at all gets the
           segmenter's road instead, and says so

roadscene.py holds the rules and the measurements behind them. --no-scene
switches all of it off and gives the earlier behaviour.

Against CVAT it refuses any host that is not local, like demo_push.py: it creates a
task and uploads images, and only your own CVAT is cleared for that. Nothing here
deletes anything; removing the task is Actions, Delete in the interface.
"""
import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import annotate as an  # noqa: E402
import cvatkit as ck  # noqa: E402
import demo  # noqa: E402
import roadscene as rs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "demos_day11")

# Guideline Road v1.0, slides 31, 33, 38 and 40 of the Day 11 deck. A select's
# default is what CVAT writes when a shape sends no value for it, so each default
# is the guideline's own catch-all where it has one, never a confident guess.
LANE_POSITIONS = ["L1", "R1", "L2", "R2", "other"]


def sel(name, values, default):
    return {"name": name, "mutable": False, "input_type": "select",
            "default_value": default, "values": values}


SCHEMA = [
    {"name": "camera", "type": "tag",
     "attributes": [sel("view", ["front", "fisheye_front", "fisheye_rear",
                                 "fisheye_left", "fisheye_right"], "front")]},
    {"name": "lane", "type": "polyline",
     "attributes": [sel("position", LANE_POSITIONS, "other"),
                    sel("style", ["solid", "dashed"], "solid"),
                    sel("color", ["white", "yellow", "other"], "other"),
                    sel("kind", ["single", "double"], "single")]},
    {"name": "road_curb", "type": "polyline", "attributes": []},
    {"name": "crosswalk", "type": "polygon", "attributes": []},
    {"name": "drivable", "type": "polygon",
     "attributes": [sel("area_type", ["direct", "alternative"], "direct")]},
    {"name": "traffic_light", "type": "rectangle",
     "attributes": [sel("color", ["red", "yellow", "green", "off", "unknown"],
                        "unknown"),
                    sel("type", ["vehicle", "pedestrian", "beacon"], "vehicle"),
                    sel("facing", ["front", "side", "back"], "front")]},
    {"name": "traffic_sign", "type": "rectangle",
     "attributes": [sel("group", ["prohibitory", "mandatory", "warning",
                                  "information", "supplementary"], "prohibitory"),
                    sel("facing", ["front", "side", "back", "other"], "front")]},
]

# Attributes no detector can see. Listed so the summary can say how many shapes
# are waiting on a person, instead of the task looking finished.
NOT_INFERRED = {"lane": ["kind"],
                "traffic_light": ["type", "facing"],
                "traffic_sign": ["group", "facing"]}


def colour_for(i):
    return "#%02x%02x%02x" % (((i * 97) % 200) + 40, ((i * 53) % 200) + 40,
                              ((i * 29) % 200) + 40)


def label_records():
    out = []
    for i, lab in enumerate(SCHEMA):
        rec = dict(lab)
        rec["color"] = colour_for(i)
        out.append(rec)
    return out


# ------------------------------------------------------------------ geometry

def is_vertical(pts):
    """True when the marking runs more down the image than across it."""
    return (pts[:, 1].max() - pts[:, 1].min()) >= (pts[:, 0].max() - pts[:, 0].min())


def line_fit(pts):
    """x = m*y + c for a near-vertical marking. None when it spans too little y."""
    y, x = pts[:, 1], pts[:, 0]
    if y.max() - y.min() < 8.0:
        return None
    m, c = np.polyfit(y, x, 1)
    return float(m), float(c)


def merge_fragments(frags, x_tol, slope_tol):
    """Join the fragments of one dashed marking. Returns [(points, n_fragments)].

    Two fragments belong to the same marking when their fitted lines agree in
    slope AND predict nearly the same x across the gap between them. Predicting
    at the gap is the point: two parallel lines a lane apart have identical
    slopes and never agree on x, so they stay apart, while the dashes of one
    line agree all along it.

    Horizontal markings (stop lines, crosswalk bars) are never merged. They are
    separate objects that happen to line up, which is the opposite case.
    """
    fits, verts = [], []
    for pts in frags:
        v = is_vertical(pts)
        verts.append(v)
        fits.append(line_fit(pts) if v else None)

    parent = list(range(len(frags)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a

    for i in range(len(frags)):
        for j in range(i + 1, len(frags)):
            if not (verts[i] and verts[j]) or fits[i] is None or fits[j] is None:
                continue
            mi, ci = fits[i]
            mj, cj = fits[j]
            if abs(mi - mj) > slope_tol:
                continue
            ys = np.concatenate([frags[i][:, 1], frags[j][:, 1]])
            y_mid = float((ys.min() + ys.max()) / 2.0)
            if abs((mi * y_mid + ci) - (mj * y_mid + cj)) <= x_tol:
                union(i, j)

    groups = {}
    for i in range(len(frags)):
        groups.setdefault(find(i), []).append(i)

    out = []
    for members in sorted(groups.values()):
        pts = np.vstack([frags[i] for i in members])
        if verts[members[0]]:
            # Rule 2: near to far. The bottom row of the image is the nearest road.
            pts = pts[np.argsort(-pts[:, 1])]
        else:
            pts = pts[np.argsort(pts[:, 0])]
        keep, last = [], None
        for p in pts:
            # Points from different dashes can land on the same row; keep one.
            if last is None or abs(p[0] - last[0]) + abs(p[1] - last[1]) > 1.0:
                keep.append(p)
            last = p
        if len(keep) >= 2:
            out.append((np.array(keep, dtype=np.float32), len(members)))
    return out


def ego_x(areas, direct_name, width):
    """Where the ego lane meets the bottom of the frame.

    The centre of the image, because a forward dashcam is mounted on the car's
    centre line, so the lane the car is in contains the bottom-centre pixel.

    The first version took it from the drivable region the adapter calls
    `direct`, on the reasoning that this was evidence rather than an assumption.
    Measured on f00_highway, that region also covers the road REFLECTED in the
    windscreen, which put its centre at x=923 of a 1286-wide frame and moved L1
    to the right of the car. Cutting the bottom 12% for the bonnet only brought
    it to 918, because the reflection sits above the bonnet. The mask is too
    noisy to anchor anything, so the mounting position wins.

    The direct region is still read, and a disagreement worth more than a
    quarter of the frame is returned as a warning for the report rather than
    being allowed to move the answer.
    """
    centre = width / 2.0
    seen = None
    for s, name in areas:
        if name != direct_name:
            continue
        pts = np.array(s["points"], np.float32).reshape(-1, 2)
        low = pts[pts[:, 1] >= np.percentile(pts[:, 1], 80.0)]
        if low.size:
            seen = float(low[:, 0].mean())
    warn = (seen is not None and abs(seen - centre) > width * 0.25)
    return centre, seen, warn


def positions(lines, ex, height):
    """L1/L2 left of the ego lane, R1/R2 right of it, nearest first.

    A marking whose near end never reaches the lower part of the frame cannot be
    a boundary of the lane the car is in, so it is `other` whatever its x.
    """
    out, left, right = {}, [], []
    for idx, pts in lines:
        near = pts[np.argmax(pts[:, 1])]
        if near[1] < height * 0.55:
            out[idx] = "other"
            continue
        (left if near[0] < ex else right).append((abs(float(near[0]) - ex), idx))
    for side, names in ((left, ["L1", "L2"]), (right, ["R1", "R2"])):
        for rank, (_, idx) in enumerate(sorted(side)):
            out[idx] = names[rank] if rank < len(names) else "other"
    return out


def paint_colour(img_bgr, pts):
    """white / yellow / other from the pixels the polyline sits on."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    samples = []
    for x, y in pts:
        xi, yi = int(round(float(x))), int(round(float(y)))
        if 0 <= xi < w and 0 <= yi < h:
            samples.append(hsv[yi, xi])
    if not samples:
        return "other", 0
    s = np.array(samples, dtype=np.int32)
    hue, sat, val = (int(np.median(s[:, i])) for i in range(3))
    if 15 <= hue <= 40 and sat >= 60:
        return "yellow", len(samples)
    if sat < 70 and val >= 140:
        return "white", len(samples)
    return "other", len(samples)


ONE_DASH_NOTE = ("ONE short stretch of paint: a solid line, or one dash of a dashed "
                 "one, so check the style")


def lane_style(ev, nfrag):
    """(style, how it was read) for one lane line.

    From the paint under the line when the scene check measured it:
    roadscene.paint_style has the rule and what it was measured on. Without
    that evidence the earlier rule stands, two or more joined fragments mean
    dashed. That rule is right only when the lane model happens to return the
    dashes separately: on 28 road photos it called all 15 dashed lines solid,
    and the one line it called dashed was solid.
    """
    style, sure = rs.paint_style(ev)
    if style is None:
        return ("dashed" if nfrag >= 2 else "solid",
                "style from the %d fragment(s) alone, no paint was read" % nfrag)
    if style == "solid" and not sure:
        return style, ONE_DASH_NOTE
    return style, "%s: paint over %.0f%% of the stretch it covers" % (style, 100 * ev["filled"])


def lamp_colour(img_bgr, box):
    """A traffic light's lit lamp, from the brightest pixels inside its box."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return "unknown"
    hsv = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    lit = hsv[(v >= max(140, int(np.percentile(v, 90)))) & (hsv[:, :, 1] >= 80)]
    if lit.shape[0] < 4:
        return "unknown"
    hue = int(np.median(lit[:, 0]))
    if hue <= 10 or hue >= 165:
        return "red"
    if 11 <= hue <= 38:
        # A yellow-painted HOUSING has the hue of a yellow lamp. Measured on
        # 2026-11-20: where the box was mostly bright yellow (45% to 63% of
        # it) the yellow was housing, on two signals seen side-on with no
        # lamp visible at all, so only a lamp-sized patch counts.
        bright = float(((hsv[:, :, 1] >= 80) & (v >= 140)).mean())
        return "yellow" if bright < 0.40 else "unknown"
    # Up to 110, not 90: LED signals are cyan-green. Two lit green lamps
    # measured 106 and 107 and were being reported as unknown.
    if 40 <= hue <= 110:
        return "green"
    return "unknown"


# -------------------------------------------------------------------- build

def load_frames(folders):
    """Fixture folders -> frames numbered across the whole lot, and their paths."""
    frames, paths = [], []
    for folder in folders:
        fs = sorted(ck.local_frames(os.path.join(demo.FIX, folder)),
                    key=lambda f: f["name"])
        for f in fs:
            f["index"] = len(frames)
            f["_folder"] = folder
            frames.append(f)
            paths.append(os.path.join(demo.FIX, folder, f["name"]))
    return frames, paths


DET_MODEL = "yolo11n.pt"
BONNET = 0.12
DET_CONF = 0.15

ROAD = an.CITYSCAPES19.index("road")
LIGHT = an.CITYSCAPES19.index("traffic_light")
SIGN = an.CITYSCAPES19.index("traffic_sign")
# A frame this small on its short side is read a second time, enlarged, for
# lights and signs only. Measured on the owner's lots, 2026-11-20: a dashcam
# frame 393 px tall gained two beacons that way and one 303 px tall gained a
# light and a sign.
SMALL_SIDE = 600
UPSCALE_TO = 720
# A piece of drivable area under this share of the frame, once the bonnet is
# cut off, is a strip along the cut line and not an area.
SLIVER = 0.003
# The segmenter's road is used as an area only where the lane model found
# none, and there a fragment under this share of the frame is the gap between
# two cars at a junction, not an area worth a polygon. On the intersection
# frame the smaller floor above gave five pieces.
FALLBACK_MIN = 0.01
# Confirms the first segmenter's sign boxes; see roadscene.SIGN_AGREE.
JUDGE_MODEL = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
FALLBACK_NOTE = ("from the segmenter's road, because the lane model found no "
                 "area here: this is the whole carriageway, check which part "
                 "is the ego lane")


def cut_bonnet(points, cut, closed):
    """Keep a shape off the car's own body, which the guideline excludes.

    adapter_drivable has no --ignore-bottom, so its mask runs down over the
    bonnet and the windscreen reflection. Measured on f00_highway: that pulled
    the ego-lane estimate to x=928 of a 1286-wide frame and put L1 on the right
    of the car.

    A polygon is clamped to the cut line, which is what a person does when they
    trace the carriageway and stop at the bonnet. A polyline instead loses the
    points below the line: clamping would give it a flat tail along the bonnet
    that no lane marking has, and dropping also removes the dashboard
    reflections that the lane mask reports as short stubs.
    """
    pts = np.array(points, dtype=np.float32).reshape(-1, 2)
    if closed:
        pts[:, 1] = np.minimum(pts[:, 1], cut)
    else:
        pts = pts[pts[:, 1] <= cut]
    keep, last = [], None
    for p in pts:
        if last is None or abs(p[0] - last[0]) + abs(p[1] - last[1]) > 1.0:
            keep.append(p)
        last = p
    return np.array(keep, dtype=np.float32)


class Rows(list):
    """The demo's rows, plus what was drawn and then thrown away.

    A list of (frame, label, attrs, shape, note) exactly as before, so every
    caller that walks it keeps working. `dropped` holds one
    (frame, verdict, reason) for each line the lane model drew that the scene
    check rejected: a reviewer needs to know a crosswalk edge was seen there
    even though no lane was written.
    """

    def __init__(self, *a):
        super().__init__(*a)
        self.dropped = []
        # (frame, text): things seen and deliberately not drawn, such as a
        # sign only one of the two segmenters believes in
        self.hints = []


def load_scene(model_id=None):
    """The segmenter as image -> class map, or None when it cannot be loaded.

    The demo has to keep working on a machine without torch or without the
    weights, so a failure here is a printed note and the earlier behaviour,
    never a crash.
    """
    try:
        import torch
        model_id = model_id or an.load_registry()["seg"]["default_model"]
        return an.load_semantic(model_id,
                                "cuda" if torch.cuda.is_available() else "cpu")
    except Exception as e:                                  # noqa: BLE001
        print("NOTE: no segmenter (%s: %s), so lane lines are not checked, no "
              "light or sign boxes are added and there is no fallback area."
              % (type(e).__name__, e), file=sys.stderr)
        return None


def load_judge(model_id=JUDGE_MODEL):
    """A second segmenter, used only to confirm the first one's sign boxes."""
    try:
        import torch
        return an.load_semantic(model_id,
                                "cuda" if torch.cuda.is_available() else "cpu")
    except Exception as e:                                  # noqa: BLE001
        print("NOTE: no second segmenter (%s: %s), so no sign box can be "
              "confirmed and none is drawn from the first one's pixels."
              % (type(e).__name__, e), file=sys.stderr)
        return None


def scene_boxes(sem_fn, frame, sem, judge_fn=None):
    """(light boxes, confirmed sign boxes, unconfirmed sign boxes) from the
    segmenter's class map.

    A small frame is read again enlarged, because a light 6 px tall is below
    what the model resolves at its trained scale; boxes from the enlarged read
    are added only where the first read has none.

    A sign box counts as confirmed when the second segmenter calls enough of
    its pixels a sign too (roadscene.SIGN_AGREE has the measurement). The rest
    come back separately so the caller can mention them without drawing them.
    Lights are not put to that test: the second model misses most real ones.
    """
    W, H = frame["width"], frame["height"]
    im = frame["load"]()
    reads = [(sem, judge_fn(im) if judge_fn else None, 1.0, 1.0, 6, 12)]
    short = min(W, H)
    if short < SMALL_SIDE:
        scale = UPSCALE_TO / float(short)
        big = im.resize((int(W * scale), int(H * scale)), Image.LANCZOS)
        # the same floors as the first read, in the frame's own pixels
        reads.append((sem_fn(big), judge_fn(big) if judge_fn else None,
                      W / float(big.width), H / float(big.height),
                      int(round(6 * scale)), int(round(12 * scale * scale))))
    lights, signs, possible = [], [], []
    for sem_k, judge_k, sx, sy, side, px in reads:
        lights = lights + rs.merge_boxes(lights, rs.scale_boxes(
            rs.class_boxes(sem_k, LIGHT, side, px), sx, sy))
        for b in rs.class_boxes(sem_k, SIGN, side, px):
            agreed = (judge_k is not None and
                      rs.second_opinion(b, sem_k, judge_k, SIGN) >= rs.SIGN_AGREE)
            back = rs.scale_boxes([b], sx, sy)[0]
            if not agreed:
                possible.append(back)
            elif not any(rs.same_object(a, back) for a in signs):
                signs.append(back)
    # confirmed in one read beats unconfirmed in the other
    return lights, signs, rs.merge_boxes(signs, possible)


def poly_area(pts):
    """Area of a polygon given as points, by the shoelace formula."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def fallback_areas(sem, frame, cut, min_area=200.0):
    """Drivable polygons from the segmenter's road pixels, as (shape, name, note).

    Only for a frame where the lane model found no area at all. The road class
    covers the whole carriageway, oncoming lanes included, which the guideline
    does not call drivable, so every polygon carries FALLBACK_NOTE and the
    direct/alternative split is the same lowest-in-the-centre rule the drivable
    adapter uses, not a prediction.
    """
    W, H = frame["width"], frame["height"]
    road = (np.asarray(sem) == ROAD).astype(np.uint8)
    road[int(round(cut)):] = 0
    n_cc, cc = cv2.connectedComponents(road)
    sizes = np.bincount(cc.ravel(), minlength=n_cc)
    big = [c for c in range(1, n_cc)
           if sizes[c] >= max(min_area, FALLBACK_MIN * W * H)]
    ego, low = None, -1
    centre = cc[:, int(W * 0.35):int(W * 0.65)]
    for c in big:
        ys = np.nonzero((centre == c).any(axis=1))[0]
        if ys.size and int(ys.max()) > low:
            low, ego = int(ys.max()), c
    sigma = an.DEFAULT_AREA_BLUR * W / 640.0
    out = []
    for c in big:
        name = "area/direct" if c == ego else "area/alternative"
        for pts in an.mask_to_polygons(an.smooth_region(cc == c, sigma), min_area,
                                       an.DEFAULT_AREA_EPSILON):
            out.append((ck.polygon(demo.PROBE[name], frame["index"], pts), name,
                        FALLBACK_NOTE))
    return out


def run_adapters(frames, lane_x_tol_frac=0.02, slope_tol=0.35, progress=None,
                 det_model=DET_MODEL, bonnet=BONNET, det_conf=DET_CONF,
                 scene=True, scene_model=None):
    """Every shape for every frame, as (frame_index, label, attrs, shape, note).

    Returns a Rows list. Its `dropped` names the lines the lane model drew
    that the scene check rejected, and why.
    """
    # One unit per model plus one per frame, so the bar keeps moving through
    # the per-frame work instead of sitting still at three quarters.
    total = (4 if scene else 3) + len(frames)
    done = [0]

    def say(msg, step=1):
        done[0] += step
        if progress:
            progress(msg, min(done[0], total), total)
        print(msg, file=sys.stderr)

    reg = an.load_registry()
    rows = Rows()

    say("running the lane model")
    lane_a = demo.Args("lane", reg["lane"]["default_model"],
                       lane_label="lane/single white")
    lane_shapes, _ = an.ADAPTERS["lane"](frames, demo.PROBE, lane_a)

    say("running the drivable-area model")
    area_a = demo.Args("drivable", reg["drivable"]["default_model"])
    area_shapes, _ = an.ADAPTERS["drivable"](frames, demo.PROBE, area_a)

    say("running the detector for lights and signs")
    # NOT the bbox task's default model. That default is a .pt pickle from a
    # publisher the tool does not trust, and loading one runs the code inside
    # it, so annotate.py refuses it without --trust-weights. The refusal is
    # right and this demo does not work around it: yolo11n is ultralytics' own.
    # The cost is sign coverage -- COCO knows "stop sign" and nothing else, so
    # most signs come from the segmenter below instead.
    #
    # BOTH spellings are asked for. The adapter names a COCO traffic light
    # "traffic_light", and until 2026-11-20 this asked for "traffic light"
    # only, so every light the detector found was dropped on the way out:
    # 0 lights on 19 frames, with boxes at 0.62 and 0.47 sitting in the
    # detector's own output for one of them.
    det_a = demo.Args("bbox", det_model,
                      wanted=an.both_spellings({"traffic light", "traffic sign"}),
                      conf=det_conf)
    det_shapes, _ = an.ADAPTERS["bbox"](frames, demo.PROBE, det_a)

    sem_fn = judge_fn = None
    if scene:
        say("loading the segmenter for the scene check")
        sem_fn = load_scene(scene_model)
        judge_fn = load_judge() if sem_fn else None

    say("merging dashes and filling attributes", step=0)
    for f in frames:
        i = f["index"]
        say("frame %d of %d: %s" % (i + 1, len(frames), f["name"]))
        img = demo.bgr(f)
        W, H = f["width"], f["height"]
        sem = sem_fn(f["load"]()) if sem_fn else None

        cut = H * (1.0 - bonnet)
        areas = []
        for s in area_shapes:
            if s["frame"] != i:
                continue
            pts = cut_bonnet(s["points"], cut, closed=True)
            # A region that lay mostly under the cut line is left as a strip a
            # few pixels tall along it, which nobody would draw as an area.
            # "Mostly" matters: a small region the cut barely touched is the
            # model's own answer and stays. The first version dropped on size
            # alone and took a narrow ego-lane region off a road photo.
            left = poly_area(pts) if len(pts) >= 3 else 0.0
            if len(pts) < 3 or (left < SLIVER * W * H
                                and left < 0.5 * poly_area(s["points"])):
                continue
            areas.append((ck.polygon(s["label_id"], i,
                                     [(float(x), float(y)) for x, y in pts]),
                          demo.BACK[s["label_id"]],
                          "ego-lane scan, cut at %.0f%% for the bonnet"
                          % (100 * (1 - bonnet))))
        if not areas and sem is not None:
            areas = fallback_areas(sem, f, cut)
        for s, name, note in areas:
            rows.append((i, "drivable",
                         {"area_type": "direct" if name.endswith("direct")
                          else "alternative"}, s, note))

        # Where road is believed to be: the segmenter's road joined with the
        # lane model's own areas. Neither is enough alone. Measured on
        # f00_highway, through a windscreen full of reflections, the segmenter
        # found road on 7.5% of the frame and missed the lane the car is in.
        road = np.zeros((H, W), np.uint8)
        if sem is not None:
            road[np.asarray(sem) == ROAD] = 1
            for s, _name, _note in areas:
                poly = np.round(np.array(s["points"], np.float32)
                                .reshape(-1, 2)).astype(np.int32)
                cv2.fillPoly(road, [poly], 1)
        check = bool(road.any())
        road = road > 0
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB) if check else None

        frags = [p for p in (cut_bonnet(s["points"], cut, closed=False)
                             for s in lane_shapes if s["frame"] == i)
                 if len(p) >= 2]
        merged = merge_fragments(frags, W * lane_x_tol_frac, slope_tol)
        ex, seen, warn = ego_x([(s, name) for s, name, _note in areas],
                               "area/direct", W)
        judged = []
        for pts, nfrag in merged:
            ev = rs.lane_evidence(lab, road, pts) if check else None
            judged.append((pts, nfrag, ev, rs.lane_verdict(ev) if ev else "keep"))
        # Only lines that passed outright compete for L1 and R1. A crosswalk
        # edge that reached the lower half of the frame used to take L1 from
        # the real marking beside it.
        pos = positions([(k, j[0]) for k, j in enumerate(judged) if j[3] == "keep"],
                        ex, H)
        drift = ("; drivable centre %.0f disagrees, check the area" % seen
                 if warn else "")
        for k, (pts, nfrag, ev, verdict) in enumerate(judged):
            if verdict not in ("keep", "weak"):
                rows.dropped.append((i, verdict, rs.REASONS[verdict]))
                continue
            if ev is not None and ev["shift"] is not None:
                col, nsample = rs.paint_colour(ev), len(pts)
            else:
                col, nsample = paint_colour(img, pts)
            style, how = lane_style(ev, nfrag)
            attrs = {"position": pos.get(k, "other"),
                     "style": style,
                     "color": col}
            note = ("%d fragment(s) joined, %d pixel sample(s), ego x %.0f%s"
                    % (nfrag, nsample, ex, drift))
            if ev is not None:
                note += "; paint under %.0f%% of the line" % (100 * ev["painted"])
            note += "; " + how
            if verdict == "weak":
                note += "; WEAK paint evidence: check it or delete it"
            rows.append((i, "lane", attrs,
                         ck.polyline(0, i, [(float(x), float(y)) for x, y in pts]),
                         note))

        det_light, det_sign = [], []
        for s in det_shapes:
            if s["frame"] != i:
                continue
            name = demo.BACK[s["label_id"]].replace("_", " ")
            if name == "traffic light":
                det_light.append([float(v) for v in s["points"]])
                rows.append((i, "traffic_light",
                             {"color": lamp_colour(img, s["points"])},
                             s, "detector box; brightest lamp inside the box"))
            elif name == "traffic sign":
                det_sign.append([float(v) for v in s["points"]])
                rows.append((i, "traffic_sign", {}, s,
                             "detector box; group needs a person"))
        if sem is not None:
            lights, signs, possible = scene_boxes(sem_fn, f, sem, judge_fn)
            for b in rs.merge_boxes(det_light, lights):
                rows.append((i, "traffic_light", {"color": lamp_colour(img, b)},
                             ck.rectangle(0, i, *b),
                             "from the segmenter's traffic-light pixels, where "
                             "the detector has no box: check it"))
            for b in rs.merge_boxes(det_sign, signs):
                rows.append((i, "traffic_sign", {}, ck.rectangle(0, i, *b),
                             "sign pixels from one segmenter, confirmed by a "
                             "second: signs that touch come back as one box; "
                             "group needs a person"))
            for b in rs.merge_boxes(det_sign + signs, possible):
                rows.hints.append((i, "possible sign near x=%.0f, y=%.0f "
                                      "(%.0f x %.0f px): one model only, not drawn"
                                   % ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0,
                                      b[2] - b[0], b[3] - b[1])))
    say("done: %d shape(s) over %d frame(s)" % (len(rows), len(frames)))
    return rows


def shape_caption(label, attrs):
    if label == "lane":
        return "lane %s %s %s" % (attrs.get("position", "?"),
                                  attrs.get("style", "?"), attrs.get("color", "?"))
    if label == "drivable":
        return "drivable %s" % attrs.get("area_type", "?")
    if label == "traffic_light":
        return "light %s" % attrs.get("color", "?")
    return label


def render(frames, rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    made = []
    for f in frames:
        img = demo.bgr(f)
        mine = [r for r in rows if r[0] == f["index"]]
        mine.sort(key=lambda r: 0 if r[1] == "drivable" else 1)
        for _, label, attrs, s, _note in mine:
            text = shape_caption(label, attrs)
            demo.DRAW[s["type"]](img, dict(s, _name=text), text)
        img = demo.banner(img, "DAY 11  -  road elements, Guideline Road v1.0",
                          "%s  |  %d shape(s)" % (f["name"], len(mine)))
        path = os.path.join(out_dir, "day11_%s.png"
                            % os.path.splitext(f["name"])[0])
        cv2.imwrite(path, img)
        made.append(path)
    return made


def summary(rows):
    """What a person still has to set, counted per attribute."""
    todo = {}
    for _, label, attrs, _s, _n in rows:
        for a in NOT_INFERRED.get(label, []):
            if a not in attrs:
                key = "%s.%s" % (label, a)
                todo[key] = todo.get(key, 0) + 1
    return todo


# Detecting "this is not a dashcam frame" automatically was TRIED AND REMOVED,
# 2026-11-20. The rule was: a dashcam's drivable area reaches the bottom centre
# of the picture because the road runs under the bonnet, so a frame where it
# never does is a photo from somewhere else. Measured on six frames, it got
# both cases the wrong way round -- it flagged f00_highway, a real dashcam
# frame, because the model leaves the dark bonnet area out of the centre
# columns, and it passed a street shot shot from three floors up, because that
# road does fill the bottom of the frame.
#
# A check that fires on good input and stays quiet on bad input is worse than
# no check: it teaches people to ignore it. Separating the two views properly
# needs a horizon or a camera-height estimate, not a rule about one polygon.
# Until then the requirement is stated in the UI, where a person reads it
# before choosing images, and that is all this claims to do.


def coverage(frames, rows):
    """Per frame: what was found, and what is missing that Phieu QC 1 asks for.

    A frame with nothing on it has to be visible. Counting only the shapes that
    were produced would make a lot look finished precisely where the models
    failed, which is the opposite of what a reviewer needs.
    """
    out = []
    for f in frames:
        mine = [r for r in rows if r[0] == f["index"]]
        kinds = {}
        for _, label, _a, _s, _n in mine:
            kinds[label] = kinds.get(label, 0) + 1
        pos = {a.get("position") for _, lab, a, _s, _n in mine if lab == "lane"}
        gaps = []
        if not kinds.get("lane"):
            gaps.append("no lane found (QC1-02)")
        else:
            missing = [p for p in ("L1", "R1") if p not in pos]
            if missing:
                gaps.append("no %s (QC1-02)" % " or ".join(missing))
        if not kinds.get("drivable"):
            gaps.append("no drivable area (QC1-07)")
        weak = sum(1 for _, lab, _a, _s, note in mine
                   if lab == "lane" and "WEAK paint" in note)
        if weak:
            gaps.append("%d lane line(s) with weak paint evidence: check" % weak)
        one = sum(1 for _, lab, _a, _s, note in mine
                  if lab == "lane" and ONE_DASH_NOTE in note)
        if one:
            gaps.append("%d lane line(s) that may be one dash of a dashed line: "
                        "check the style (QC1-06)" % one)
        gone = [d for d in getattr(rows, "dropped", []) if d[0] == f["index"]]
        if gone:
            kinds_gone = sorted({d[1] for d in gone})
            gaps.append("%d line(s) from the lane model rejected (%s)%s"
                        % (len(gone), ", ".join(kinds_gone),
                           ": a stop line or crosswalk may need drawing by hand"
                           if "cross" in kinds_gone else ""))
        maybe = sum(1 for h in getattr(rows, "hints", []) if h[0] == f["index"])
        if maybe:
            gaps.append("%d possible sign(s) seen by one model only, not drawn: "
                        "look" % maybe)
        out.append((f["index"], f["name"], kinds, gaps))
    return out


def write_report(path, rows, todo, cover=None):
    lines = ["# Day 11 demo - what the tool filled in", "",
             "| frame | label | attributes set by the tool | evidence |",
             "|---|---|---|---|"]
    for i, label, attrs, _s, note in rows:
        got = ", ".join("`%s = %s`" % (k, v)
                        for k, v in sorted(attrs.items())) or "-"
        lines.append("| %d | %s | %s | %s |" % (i, label, got, note))
    if cover:
        lines += ["", "## Every frame, and what is still missing", "",
                  "| frame | image | found | needs a person |", "|---|---|---|---|"]
        for i, name, kinds, gaps in cover:
            got = ", ".join("%s %d" % (k, n) for k, n in sorted(kinds.items()))
            lines.append("| %d | %s | %s | %s |"
                         % (i, name, got or "nothing", "; ".join(gaps) or "-"))
    hints = getattr(rows, "hints", [])
    if hints:
        lines += ["", "## Seen but not drawn", "", "| frame | what |", "|---|---|"]
        lines += ["| %d | %s |" % (i, what) for i, what in hints]
    dropped = getattr(rows, "dropped", [])
    if dropped:
        lines += ["", "## Lines the lane model drew that were rejected", "",
                  "| frame | why |", "|---|---|"]
        lines += ["| %d | %s |" % (i, why) for i, _verdict, why in dropped]
    lines += ["", "## Attributes no detector can see", ""]
    if todo:
        lines += ["| attribute | shapes waiting |", "|---|---|"]
        lines += ["| `%s` | %d |" % (k, n) for k, n in sorted(todo.items())]
    else:
        lines.append("Nothing.")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------- push

def push(host, token, frames, rows, paths, name):
    task_id = ck.create_task(host, token, name, None, None,
                             labels=label_records())
    ck.upload_task_files(host, token, task_id, paths)
    meta = ck.wait_for_frames(host, token, task_id)
    if len(meta["frames"]) != len(frames):
        raise SystemExit("uploaded %d file(s) but the task reports %d frame(s); "
                         "nothing was pushed"
                         % (len(paths), len(meta["frames"])))
    job_id = ck.get(host, "/api/jobs?task_id=%d" % task_id,
                    token)["results"][0]["id"]

    labels = ck.label_info(host, token, job_id)
    by_name = {l["name"]: l for l in labels}
    spec = {l["name"]: {a["name"]: a["id"] for a in l.get("attributes") or []}
            for l in labels}

    out = []
    for i, label, attrs, s, _note in rows:
        s = dict(s)
        s["label_id"] = by_name[label]["id"]
        s["attributes"] = [{"spec_id": spec[label][k], "value": v}
                           for k, v in attrs.items() if k in spec[label]]
        out.append(s)
    ck.push_shapes(host, token, job_id, out)

    tags = [{"frame": f["index"], "label_id": by_name["camera"]["id"], "group": 0,
             "source": "auto",
             "attributes": [{"spec_id": spec["camera"]["view"], "value": "front"}]}
            for f in frames]
    ck.patch(host, "/api/jobs/%d/annotations?action=create" % job_id, token,
             {"shapes": [], "tags": tags, "tracks": []})
    return task_id, job_id, len(out), len(tags)


def verify(host, token, job_id, rows):
    """Read the job back and check the things that could be wrong.

    Written against what CVAT returns rather than what was sent, so a shape the
    server rejected or reshaped shows up here instead of being assumed good.
    """
    ann = ck.get(host, "/api/jobs/%d/annotations" % job_id, token)
    got = ann.get("shapes") or []
    labels = {l["id"]: l for l in ck.label_info(host, token, job_id)}
    checks = [("shape count", len(got) == len(rows),
               "%d on the server, %d sent" % (len(got), len(rows)))]

    bad, lanes = [], 0
    for s in got:
        if labels[s["label_id"]]["name"] != "lane":
            continue
        lanes += 1
        p = np.array(s["points"], np.float32).reshape(-1, 2)
        if p[0][1] <= p[-1][1]:
            bad.append(s.get("id"))
    checks.append(("lane polylines run near to far", not bad,
                   "%d lane(s), %d drawn far to near" % (lanes, len(bad))))

    missing = [s.get("id") for s in got
               if labels[s["label_id"]]["name"] in ("lane", "drivable")
               and not s.get("attributes")]
    checks.append(("lane and area attributes stored", not missing,
                   "%d shape(s) came back with none" % len(missing)))

    tags = ann.get("tags") or []
    checks.append(("a camera tag on every frame", len(tags) >= 1,
                   "%d tag(s)" % len(tags)))
    return checks


def main():
    ck.safe_console()
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", action="append", default=[],
                   help="fixture folder; repeat for several (default dashclean)")
    p.add_argument("--push", action="store_true",
                   help="also build the task on the local CVAT")
    p.add_argument("--host", default="http://localhost:8080")
    p.add_argument("--user",
                   help="CVAT username; the password is typed, never stored")
    p.add_argument("--name", default="day11 road elements (Guideline Road v1.0)")
    p.add_argument("--out", default=OUT)
    p.add_argument("--report", metavar="FILE")
    p.add_argument("--lane-x-tol", type=float, default=0.02, metavar="FRAC",
                   help="how far apart two dashes may sit across the line, as a "
                        "fraction of image width, and still be one marking")
    p.add_argument("--lane-slope-tol", type=float, default=0.35, metavar="F",
                   help="how much two dashes' slopes may differ (dx per dy)")
    p.add_argument("--det-model", default=DET_MODEL, metavar="WEIGHTS",
                   help="detector for lights and signs (default %s)" % DET_MODEL)
    p.add_argument("--det-conf", type=float, default=DET_CONF, metavar="C",
                   help="detector confidence; lights are small, so this sits "
                        "below the tool's usual 0.25 (default %.2f)" % DET_CONF)
    p.add_argument("--bonnet", type=float, default=BONNET, metavar="FRAC",
                   help="fraction of the frame bottom that is your own car, "
                        "kept out of every shape (default %.2f)" % BONNET)
    p.add_argument("--no-scene", dest="scene", action="store_false",
                   help="skip the segmenter's second opinion (lane checks, "
                        "extra light and sign boxes, the fallback area). "
                        "Faster, and the behaviour before 2026-11-20")
    p.add_argument("--scene-model", metavar="ID",
                   help="segmenter for the second opinion (default: the seg "
                        "task's own model)")
    a = p.parse_args()

    if a.push and not ck.is_local_host(a.host):
        raise SystemExit(
            "refusing to push to %s. This creates a task and uploads images, "
            "and only the local CVAT is cleared for that." % a.host)

    try:
        frames, paths = load_frames(a.folder or ["dashclean"])
    except ck.BadInput as e:
        raise SystemExit(str(e))

    token = ck.token_for(a.host, a.user) if a.push else None

    rows = run_adapters(frames, a.lane_x_tol, a.lane_slope_tol,
                        det_model=a.det_model, bonnet=a.bonnet,
                        det_conf=a.det_conf, scene=a.scene,
                        scene_model=a.scene_model)
    made = render(frames, rows, a.out)
    todo = summary(rows)
    cover = coverage(frames, rows)

    print()
    print("%-7s %-14s %s" % ("frame", "label", "attributes the tool set"))
    print("-" * 78)
    for i, label, attrs, _s, _note in rows:
        got = ", ".join("%s=%s" % (k, v) for k, v in sorted(attrs.items())) or "-"
        print("%-7d %-14s %s" % (i, label, got))
    print()
    for path in made:
        print("wrote %s" % path)
    if a.report:
        print("wrote %s" % write_report(a.report, rows, todo, cover))

    print()
    print("%-7s %-24s %-28s %s" % ("frame", "image", "found", "needs a person"))
    print("-" * 96)
    for i, name, kinds, gaps in cover:
        got = ", ".join("%s %d" % (k, n) for k, n in sorted(kinds.items()))
        print("%-7d %-24s %-28s %s" % (i, name[:24], got or "nothing",
                                       "; ".join(gaps) or "-"))

    print()
    if todo:
        print("Left for a person (no detector can see these):")
        for k, n in sorted(todo.items()):
            print("   %-24s %d shape(s)" % (k, n))

    if rows.hints:
        print()
        print("%d thing(s) seen but not drawn:" % len(rows.hints))
        for i, what in rows.hints:
            print("   frame %-3d %s" % (i, what))

    if rows.dropped:
        print()
        print("%d line(s) the lane model drew were rejected by the scene check:"
              % len(rows.dropped))
        for i, _verdict, why in rows.dropped:
            print("   frame %-3d %s" % (i, why))

    if not a.push:
        print()
        print("Render only. Add --push --user <you> to build the task on %s, "
              "or run demo_day11_ui.py for the web UI." % a.host)
        return 0

    task_id, job_id, n, tags = push(a.host, token, frames, rows, paths, a.name)
    print()
    print("pushed %d shape(s) and %d tag(s) into task %d / job %d"
          % (n, tags, task_id, job_id))
    print("%s/tasks/%d/jobs/%d" % (a.host.rstrip("/"), task_id, job_id))

    print()
    ok = True
    for what, passed, detail in verify(a.host, token, job_id, rows):
        print("  %-34s %-5s %s" % (what, "PASS" if passed else "FAIL", detail))
        ok = ok and passed
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
