#!/usr/bin/env python3
"""Pre-annotate a CVAT job, routing to whichever model suits the task.

  python annotate.py --task seg   --job 1020 --user <id> --push
  python annotate.py --task bbox  --job 318  --user <id> --push
  python annotate.py --task pose  --job NNN  --user <id> --push
  python annotate.py --tasks                      # what each task routes to

One shared CVAT client (cvatkit.py), one small adapter per annotation type.
Which model each task uses lives in tasks.json, so swapping a model is a data
change rather than a code change.

Nothing here is an answer. Every shape still needs a human to check it, and
accuracy has never been measured against ground truth. Shapes are written
source=manual by default, so a finished sample shows no "(AUTO)" mark; lidar3d,
the N1-01A pre-label, writes source=auto instead, and --source overrides
either. A local ledger (ledger/, never committed) remembers which shapes the
tool made, so --clear still removes only its own.
"""
import argparse
import contextlib
import json
import math
import os
import re
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Work when run from any directory, and under python -I, which drops the
# script's own directory from sys.path.
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cvatkit as ck  # noqa: E402  (needs the path set above)
import framecheck  # noqa: E402
import lidar3d  # noqa: E402  (numpy only until a model loads)
import pointpillars  # noqa: E402  (the same)
import camreview  # noqa: E402  (the API client loads only with --lidar-review)
import track3d  # noqa: E402

# Cityscapes 19 eval classes, canonical order. CVAT spells two with underscores.
CITYSCAPES19 = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic_light", "traffic_sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
]
NAME_FIXUP = {"traffic light": "traffic_light", "traffic sign": "traffic_sign"}

# BDD100K detection classes, as the bbox guideline spells them.
BDD_DET = ["pedestrian", "rider", "car", "truck", "bus", "train",
           "motorcycle", "bicycle", "traffic light", "traffic sign"]
BDD_AREA = ["area/direct", "area/alternative"]
BDD_LANE = ["lane/crosswalk", "lane/double white", "lane/double yellow", "lane/double other",
            "lane/road curb", "lane/single white", "lane/single yellow", "lane/single other"]

# COCO 17 keypoint order, what every ultralytics -pose model emits.
COCO17 = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
          "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip",
          "left_knee", "right_knee", "left_ankle", "right_ankle"]


def load_registry():
    with open(os.path.join(HERE, "tasks.json"), encoding="utf-8") as fh:
        return json.load(fh)["tasks"]


def fix(n):
    return NAME_FIXUP.get(n, n)


# Publishers whose weights we load without an extra prompt. Ultralytics ships
# its own .pt files; the rest are verified HuggingFace organisations.
TRUSTED_PUBLISHERS = {"ultralytics", "nvidia", "facebook", "google", "microsoft", "openmmlab"}


def beside_script(path):
    """A relative model path that is missing from the working folder but present
    beside this script means the copy beside the script.

    Measured 2026-11-16 (B20). Run from any other folder, a bare
    'yolo11x-pose.pt' is not found in the working folder, and ultralytics then
    DOWNLOADS it from GitHub into that folder (118 MB) although a copy sits
    beside annotate.py; the cuboid model failed outright with "no such model
    file". A file in the working folder still wins, so a team's own weights of
    the same name are the ones used. A repo id is left alone, since no such
    path exists beside the script.
    """
    if os.path.isabs(path) or os.path.exists(path):
        return path
    here = os.path.join(HERE, path)
    return here if os.path.exists(here) else path


def needs_trust(model_id):
    """True when loading these weights takes --trust-weights: a repo id whose
    publisher is not on the trusted list. A local file or a bare .pt name is
    not a repo id."""
    model_id = beside_script(model_id)
    # A name ending in a weights file's extension is a file, not a repo id,
    # whether or not it is here yet: models/x.onnx in a fresh clone with no
    # models/ folder was read as the repo "models" (2026-11-25, temptool).
    if (model_id.endswith((".pt", ".pth", ".onnx", ".tflite")) or os.path.exists(model_id)
            or "/" not in model_id):
        return False
    return model_id.split("/", 1)[0].lower() not in TRUSTED_PUBLISHERS


def idle_trust_note(a, spec):
    """What to tell someone who passed --trust-weights when nothing needs it,
    or None. Pure.

    Until 2026-11-21 `--task bbox --trust-weights` meant the BDD100K-trained
    weights, because they were the registry default. The default is now a
    trusted detector, so the same command would quietly run a different model
    with the flag doing nothing. This says so, and names the command that
    still loads those weights.
    """
    if not getattr(a, "trust_weights", False):
        return None
    used = [a.model] + list(a.ensemble or []) + [getattr(a, "corroborate_model", None),
                                                 getattr(a, "head_model", None)]
    if any(m and needs_trust(m) for m in used):
        return None
    note = "note: --trust-weights has nothing to act on: %s needs no trust." % a.model
    if spec.get("opt_in_model"):
        note += (" The weights that do are --model %s --trust-weights (%s)."
                 % (spec["opt_in_model"], spec.get("opt_in_why") or "not a trusted publisher"))
    return note


def resolve_weights(model_id, trust=False):
    """Turn a HuggingFace repo id into the local .pt file ultralytics needs.

    YOLO() takes a filename or a path, not a repo id, so 'owner/name' has to be
    fetched first. The weights file is not always called best.pt, so ask the
    repo what .pt files it has rather than guessing.

    A .pt is a pickle: torch.load executes code inside it. Fetching one from an
    arbitrary account is remote code execution on whoever runs this tool, and
    teammates will run it. So anything outside TRUSTED_PUBLISHERS needs
    --trust-weights typed explicitly.
    """
    model_id = beside_script(model_id)
    if model_id.endswith(".pt") or os.path.exists(model_id):
        return model_id
    if "/" not in model_id:
        return model_id

    if needs_trust(model_id) and not trust:
        print("REFUSED: %s is not a known publisher." % model_id, file=sys.stderr)
        print("  Its weights are a .pt pickle, and loading one runs the code inside it.",
              file=sys.stderr)
        print("  Trusted without asking: %s" % ", ".join(sorted(TRUSTED_PUBLISHERS)),
              file=sys.stderr)
        print("  Pass --trust-weights if you have checked this repo and accept that.",
              file=sys.stderr)
        print("  Or leave the model flag out: no task's default is a pickle from an "
              "untrusted publisher.", file=sys.stderr)
        raise SystemExit(2)

    import urllib.request
    url = "https://huggingface.co/api/models/" + model_id
    req = urllib.request.Request(url, headers={"User-Agent": "auto-annotate"})
    with urllib.request.urlopen(req, timeout=45) as r:
        info = json.load(r)
    pts = [s["rfilename"] for s in info.get("siblings", [])
           if s["rfilename"].endswith(".pt")]
    if not pts:
        raise SystemExit("%s has no .pt weights file" % model_id)
    pts.sort(key=lambda n: (n != "best.pt", n))   # prefer best.pt when present
    from huggingface_hub import hf_hub_download
    print("fetching %s from %s" % (pts[0], model_id), file=sys.stderr)
    return hf_hub_download(model_id, pts[0])


def load_semantic(model_id, dev):
    """A verifier: returns a function image -> HxW array of Cityscapes train ids.

    Used by the ensemble. Panoptic checkpoints are collapsed to semantic here on
    purpose, because a judge only needs to answer "what class is this pixel".
    """
    import torch
    if "mask2former" in model_id.lower():
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        proc = AutoImageProcessor.from_pretrained(model_id)
        m = Mask2FormerForUniversalSegmentation.from_pretrained(model_id).to(dev).eval()

        def run(im):
            W, H = im.size
            x = proc(images=im, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = m(**x)
            r = proc.post_process_semantic_segmentation(out, target_sizes=[(H, W)])[0]
            return r.cpu().numpy().astype(np.uint8)
        return run

    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    proc = SegformerImageProcessor.from_pretrained(model_id)
    m = SegformerForSemanticSegmentation.from_pretrained(model_id).to(dev).eval()

    def run(im):
        W, H = im.size
        x = proc(images=im, return_tensors="pt").to(dev)
        with torch.no_grad():
            lg = m(**x).logits
        up = torch.nn.functional.interpolate(lg, size=(H, W), mode="bilinear",
                                             align_corners=False)
        return up.argmax(1)[0].cpu().numpy().astype(np.uint8)
    return run


def judge_region(name, mask, verifier_maps):
    """What fraction of the judges call this region's pixels the proposed class?

    Returns the mean over judges. 1.0 means every judge agrees on every pixel,
    0.0 means none of them would have called it that at all.
    """
    if not verifier_maps:
        return 1.0
    if name not in CITYSCAPES19:
        return 1.0
    idx = CITYSCAPES19.index(name)
    n = int(mask.sum())
    if n == 0:
        return 0.0
    return float(np.mean([float((vm[mask] == idx).sum()) / n for vm in verifier_maps]))


def pixel_outline(pts, min_area, width=None, height=None):
    """Turn a cv2 contour into an outline CVAT exports as the same pixels.

    CVAT's "Segmentation mask" export rasterises a polygon with pycocotools
    (datumaro 0.3's PolygonsToMasks, read inside cvat_server). pycocotools
    treats pixel (i, j) as the square [i, i+1) x [j, j+1) and keeps it when
    its CENTRE (i + 0.5, j + 0.5) falls inside the polygon. cv2.findContours
    puts vertices ON the boundary pixels' indices, so every region's right
    and bottom border pixels had their centres half a pixel outside the
    outline and exported as nothing.

    The outline that exports exactly is the edge between pixels: grow the
    contour by 0.5 (mitred, so straight runs stay straight) and shift it by
    +0.5. MEASURED with CVAT's own conversion code on the segtest frames:
    labelled pixels exported wrong 3.80% -> 1.87%, border pixels left
    unpainted 34,057 -> 14,353. A shift alone (3.49%) and CVAT's own SDK
    convention, skimage contours without the shift (2.23%), both do worse.

    It also REPAIRS self-intersecting outlines: 25 of the 162 seg polygons on
    the fixtures were invalid, mostly contours pinched through one pixel.
    The repair is make_valid, NOT the usual buffer(0) trick: buffer(0) drops
    one lobe of a bow-tie outright (a test caught it keeping 38 of 50 px2).
    Repairing can split off a sliver; pieces under min_area are dropped, as
    whole regions under it already are. Points are clipped to the frame,
    because a mitred corner at the image corner can poke past it.
    """
    from shapely import make_valid
    from shapely.geometry import Polygon
    poly = Polygon(np.asarray(pts, dtype=float).reshape(-1, 2))
    if not poly.is_valid:
        poly = make_valid(poly)
    grown = poly.buffer(0.5, join_style=2, mitre_limit=2.0)
    parts = list(grown.geoms) if grown.geom_type == "MultiPolygon" else [grown]
    out = []
    for p in parts:
        if p.is_empty or p.area < min_area:
            continue
        xy = np.asarray(p.exterior.coords, dtype=float)[:-1] + 0.5
        if width is not None:
            xy[:, 0] = np.clip(xy[:, 0], 0.0, float(width))
        if height is not None:
            xy[:, 1] = np.clip(xy[:, 1], 0.0, float(height))
        if len(xy) >= 3:
            out.append(xy)
    return out


def mask_to_polygons(mask, min_area, epsilon_frac):
    """Outer contours of a boolean mask as CVAT polygons, see pixel_outline."""
    polys = []
    H, W = mask.shape[:2]
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        approx = cv2.approxPolyDP(c, epsilon_frac * cv2.arcLength(c, True), True)
        if len(approx) >= 3:
            polys.extend(pixel_outline(approx.reshape(-1, 2), min_area, W, H))
    return polys


# --------------------------------------------------------------------------
# adapters: each returns (list of CVAT shape dicts, per-class counts)
# --------------------------------------------------------------------------

def report_agreement(scores, rejected, threshold):
    """Print per-class judge agreement and the least-agreed items.

    Shared by the seg and bbox ensembles. The point is to RANK, not delete:
    measured per class, car sits near 0.96 while sidewalk sits near 0.30 and both
    are correct, so a single global cut-off removes real work.
    """
    if not scores:
        return
    print("", file=sys.stderr)
    print("judge agreement per class (threshold %.2f)" % threshold, file=sys.stderr)
    print("  %-16s %4s %6s %6s %6s %7s" % ("class", "n", "min", "med", "max", "dropped"),
          file=sys.stderr)
    for k in sorted(scores, key=lambda k: -len(scores[k])):
        v = sorted(scores[k])
        print("  %-16s %4d %6.2f %6.2f %6.2f %7d"
              % (k, len(v), v[0], v[len(v) // 2], v[-1], rejected.get(k, 0)), file=sys.stderr)
    print("  total dropped: %d" % sum(rejected.values()), file=sys.stderr)
    flat = sorted(((val, k) for k, vs in scores.items() for val in vs))[:10]
    if flat:
        print("", file=sys.stderr)
        print("least agreed, check these first in CVAT:", file=sys.stderr)
        for val, k in flat:
            print("  %-16s agreement %.2f" % (k, val), file=sys.stderr)


# Which DETECTOR classes can vouch for a SEGMENTER region of each class. The
# detector is an independent model looking at the same pixels; where it puts a
# box of a matching class over a region, the region is confirmed.
#
# Person was measured first (B1, fixtures/segtest, looked at by hand): the
# detector corroborated 0 of 7 hallucinated persons at every threshold tried,
# including a pole that has perfect person geometry, and 7 of 12 real people
# at confidence 0.05. The THING classes were measured next (B9, same frames,
# all 37 car/bus/truck/train regions labelled by eye): the detector left
# exactly 3 unconfirmed and all 3 were wrong, a street kiosk called truck, a
# city bus called train and part of the kiosk's cart called car; it confirmed
# every real car, distant ones included. So every class a detector can name
# is checked by default. It only ever writes a review score.
CORROBORATORS = {
    "person": ("pedestrian", "person"),
    "rider": ("rider", "pedestrian", "person"),
    "car": ("car",),
    "truck": ("truck",),
    "bus": ("bus",),
    "train": ("train",),
    "motorcycle": ("motorcycle",),
    "bicycle": ("bicycle",),
}
DEFAULT_CORROBORATE = ",".join(CORROBORATORS)

# Polygon simplification, as a fraction of each contour's perimeter. MEASURED
# with CVAT's own rasteriser on segtest (labelled pixels exported wrong /
# vertices across 162 polygons): 0.003 2.85% / 5,933; 0.0015 1.86% / 9,616;
# 0.001 1.66% / 11,814; 0.0007 1.30% / 13,316; 0.0004 1.17% / 15,243.
# 0.0007 is the knee: a third less export error than the old 0.0015 for 38%
# more vertices, and below it each extra vertex buys less. Every vertex is a
# handle an annotator may drag, so this is a trade, and --epsilon moves it.
DEFAULT_EPSILON = 0.0007

# What goes in each CVAT shape's `score` (0..1, filterable in CVAT's Filters
# panel). Every shape this tool pushed before carried CVAT's default of 1.0,
# i.e. silently claimed full confidence.
SCORE_CONFIRMED = 1.0
SCORE_REVIEW = 0.4


def corroboration(box, det_boxes):
    """How well any detector box covers a region box, as containment.

    The share of the SMALLER of the two boxes that their intersection covers,
    best over all detector boxes. Containment rather than IoU because the two
    models frame the same object differently: a mask hugs a person's outline
    while a box includes the gaps between the legs, and IoU punishes that
    difference even when both are plainly looking at the same person.

    `box` is a region's inclusive pixel box (left, top, right, bottom), the
    form cvatkit.mask_bbox returns; detector boxes are continuous x1 y1 x2 y2.
    """
    l, t, r, b = box
    r, b = r + 1, b + 1          # inclusive pixel box -> continuous extent
    area = float((r - l) * (b - t))
    best = 0.0
    for x1, y1, x2, y2 in det_boxes:
        ix = min(x2, r) - max(x1, l)
        iy = min(y2, b) - max(y1, t)
        if ix <= 0 or iy <= 0:
            continue
        small = min(area, (x2 - x1) * (y2 - y1))
        if small <= 0:
            continue
        best = max(best, ix * iy / small)
    return best


def csv_list(text):
    """'person, rider' -> ['person', 'rider']; '' -> []. An argparse type."""
    return [c.strip() for c in str(text).split(",") if c.strip()]


def region_verdict(name, box, det_by_class, check, strict, need=0.5):
    """Keep, flag or drop one segmenter region. Returns (verdict, score).

      ("unchecked", None)          nobody checks this class
      ("confirmed", 1.0)           a corroborating detector box covers it
      ("drop", None)               uncorroborated, and its class is strict
      ("review", 0.4)              uncorroborated: keep it, but say so

    WHY UNCORROBORATED IS FLAGGED, NOT DELETED, BY DEFAULT. On the measured
    fixtures 5 of 12 real people were uncorroborated too, and they are
    indistinguishable from the 7 hallucinations by every feature tried: shape,
    the segmenter's own score, and a second segmenter. Deleting the
    uncorroborated would delete those real people, and a person missing from a
    pre-annotation has to be drawn from scratch, which costs an annotator more
    than deleting a wrong one. So the default turns a hidden error into a
    visible, filterable one. --strict-classes trades that recall for precision
    on purpose, for a team that prefers it.
    """
    if name not in check and name not in strict:
        return "unchecked", None
    vouch = [bx for k in CORROBORATORS.get(name, ())
             for bx in det_by_class.get(k, ())]
    if box is not None and corroboration(box, vouch) >= need:
        return "confirmed", SCORE_CONFIRMED
    if name in strict:
        return "drop", None
    return "review", SCORE_REVIEW


def piece_box(points):
    """Inclusive pixel box of a polygon traced on pixel edges (pixel_outline)."""
    xs, ys = points[0::2], points[1::2]
    return (int(math.floor(min(xs))), int(math.floor(min(ys))),
            int(math.ceil(max(xs))) - 1, int(math.ceil(max(ys))) - 1)


def piece_score(points, vouch, need=0.5):
    """Score for one polygon piece of a region the detector CONFIRMED.

    The region verdict is per region, so a segment that is right in one
    place and wrong in another is vouched for as a whole: on segtest a bus
    segment also held a strip of median railing and a car with the road
    round it. In seg every piece is its own polygon, so each can be checked
    on its own. MEASURED on 73 pieces: it flagged those two, plus one sliver
    between a car and the bus that may well be bus, and changed nothing for
    people. It only ever LOWERS a confirmed piece to review; a region left
    in review stays there, and a rescued person keeps its review score.
    """
    if corroboration(piece_box(points), vouch) >= need:
        return SCORE_CONFIRMED
    return SCORE_REVIEW


def find_orphans(person_union, det_persons, min_conf, max_cover=0.10):
    """Detector person boxes the segmenter left with no person region.

    Returns [(integer box xa, ya, xb, yb), conf]. A box counts as an orphan when
    less than `max_cover` of it is any segmenter person. Measured on
    fixtures/segtest at detector conf >= 0.25: exactly two orphans, and both
    were real people when looked at -- one standing mid-road that both
    segmenters call road, one walking beside a bus that Mask2Former merged
    into the bus.
    """
    H, W = person_union.shape
    out = []
    for (x1, y1, x2, y2), conf in det_persons:
        if conf < min_conf:
            continue
        xa, ya = max(int(round(x1)), 0), max(int(round(y1)), 0)
        xb, yb = min(int(round(x2)), W), min(int(round(y2)), H)
        if xb <= xa or yb <= ya:
            continue
        cover = person_union[ya:yb, xa:xb].sum() / float((xb - xa) * (yb - ya))
        if cover < max_cover:
            out.append(((xa, ya, xb, yb), conf))
    return out


def recover_mask(box, judge_person, min_share):
    """A second model's person pixels inside an orphan box, or None.

    REAL GEOMETRY OR NOTHING. When the second model also has no person there,
    this returns None rather than falling back to the box: a rectangle
    labelled person is wrong geometry in a segmentation dataset, and it slips
    straight through if an annotator does not stop to fix it. The mid-road
    man on the fixtures is that case; both segmenters call him road, so he is
    reported for drawing by hand instead of being invented.
    """
    xa, ya, xb, yb = box
    m = np.zeros(judge_person.shape, dtype=bool)
    m[ya:yb, xa:xb] = judge_person[ya:yb, xa:xb]
    share = m.sum() / float((xb - xa) * (yb - ya))
    return m if share >= min_share else None


def settle_rescue(mask, held, cut=None):
    """The pixels a recovered person may actually claim.

    `held` is every pixel that a person region, or an earlier rescue in the
    same frame, already owns. Those stay where they are: a second outline
    over them would be the duplicated instance the guideline forbids (lines
    113 and 123), and the primary model's person geometry is the better of
    the two. The pixels the primary model gave to some OTHER class are what a
    rescue exists to take (the walker beside the bus was bus to Mask2Former),
    so it takes those, and adapter_seg makes the region that held them give
    them up.
    """
    out = np.asarray(mask, dtype=bool) & ~np.asarray(held, dtype=bool)
    if cut is not None:
        out[cut:, :] = False
    return out


def mask_shapes(task, label_id, frame, mask, min_area, epsilon):
    """The shapes one region becomes: one mask, or one polygon per piece.

    A MASK carries the region exactly as it is; a POLYGON approximates the
    same boolean array with a simplified outline. What that costs, MEASURED
    on the three seg fixtures as the pixel IoU between each true region and
    its rasterised polygons. It is NOT about small objects, which is what an
    earlier version of this comment claimed:
        terrain       0.863      fill fraction 0.04
        pole          0.899                    0.06
        sidewalk      0.903                    0.03
        road          0.966                    0.51
        car           0.996                    0.60
        traffic_light 1.000                    0.74
        traffic_sign  1.000                    0.84
    Traffic signs are among the smallest regions here and polygons reproduce
    them perfectly. The predictor is the FILL FRACTION, area over
    bounding-box area: a region that sprawls thinly across its box loses
    most, a compact one loses nothing. A mask has no outline to simplify, so
    it costs the same whatever the shape.

    Which to use is therefore a real choice, not an upgrade. Polygons stay
    editable by hand in CVAT; a mask is not.

    An empty list means the region was too small to emit. Callers use that
    to decide whether anything was produced, so it must stay a list.
    """
    if task == "segmask":
        if int(mask.sum()) < min_area:
            return []
        return [ck.mask_shape(label_id, frame, mask)]
    return [ck.polygon(label_id, frame, pts)
            for pts in mask_to_polygons(mask, min_area, epsilon)]


def outline_area(shape):
    """How much of the frame a shape covers when CVAT paints it.

    A polygon covers everything inside its outline, holes included, because
    a CVAT polygon cannot have holes. A mask covers its set pixels.
    """
    pts = shape["points"]
    if shape["type"] == "mask":
        # runs alternate off/on over the crop, starting with off; the last
        # four numbers are the crop's bounds, not runs
        return float(sum(pts[:-4][1::2]))
    xs, ys = pts[0::2], pts[1::2]
    return abs(sum(xs[i - 1] * ys[i] - xs[i] * ys[i - 1]
                   for i in range(len(xs)))) / 2.0


def layer_by_area(shapes):
    """Set z_order so that no shape is painted underneath a shape it sits in.

    WHY. mask_to_polygons keeps outer contours only, so the road polygon also
    covers every car standing on it. CVAT paints a frame's shapes in z_order
    (bindings.py fill_annotations, a stable sort, so ties keep creation
    order) and the later shape wins the pixel. With everything at z 0 the
    road could come after the cars and export their pixels as road: measured
    on the segtest fixtures, 9,728 car and 4,275 person pixels.

    CVAT's own documentation describes the fix. It cannot cut holes in a
    polygon, so the inner shape goes ABOVE the outer one on the z axis
    (docs, "Cutting holes in polygons"). Ranking by outline area, largest at
    the bottom, does that for every shape at once: a polygon lying inside
    another always has the smaller outline, so an outer shape can never end
    up on top of one it contains. Where two outlines only touch, the smaller
    one wins the shared border, which is a pixel or two either way.

    Values are distinct, 0 for the largest. Returns the same list.
    """
    order = sorted(range(len(shapes)), key=lambda i: -outline_area(shapes[i]))
    for z, i in enumerate(order):
        shapes[i]["z_order"] = z
    return shapes


def adapter_seg(frames, label_map, a):
    from transformers import (AutoImageProcessor, Mask2FormerForUniversalSegmentation,
                              SegformerForSemanticSegmentation, SegformerImageProcessor)
    import torch

    panoptic = "mask2former" in a.model.lower()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if panoptic:
        proc = AutoImageProcessor.from_pretrained(a.model)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(a.model)
    else:
        proc = SegformerImageProcessor.from_pretrained(a.model)
        model = SegformerForSemanticSegmentation.from_pretrained(a.model)
    model.to(dev).eval()
    id2label = model.config.id2label
    judges = [load_semantic(m, dev) for m in a.ensemble]
    print("device %s | %s | %d judge(s)%s"
          % (dev, "panoptic" if panoptic else "semantic", len(judges),
             (": " + ", ".join(a.ensemble)) if judges else ""), file=sys.stderr)

    check = set(a.corroborate_classes)
    strict = set(a.strict_classes)
    unknown = sorted((check | strict) - set(CORROBORATORS))
    if unknown:
        # A class with no detector equivalent can never be confirmed, so every
        # region of it would land in review (or be dropped in strict mode).
        # Refusing is kinder than doing that quietly.
        raise SystemExit("cannot corroborate %s: no detector class vouches for "
                         "it. Corroboratable classes: %s"
                         % (", ".join(unknown), ", ".join(sorted(CORROBORATORS))))
    detector = None
    if check or strict or a.recover_misses:
        from ultralytics import YOLO
        detector = YOLO(resolve_weights(a.corroborate_model, a.trust_weights))
    if check or strict:
        print("corroborating %s with %s at conf >= %.2f%s"
              % (", ".join(sorted(check | strict)), a.corroborate_model,
                 a.corroborate_conf,
                 ("; STRICT for %s" % ", ".join(sorted(strict))) if strict else ""),
              file=sys.stderr)
    recover_judge = None
    if a.recover_misses:
        recover_judge = load_semantic(a.recover_model, dev)
        print("recovering missed persons where %s outlines them (detector conf "
              ">= %.2f)" % (a.recover_model, a.recover_conf), file=sys.stderr)
    # One detector pass serves both jobs, at the LOWER of the two floors; each
    # job then filters to its own. Vouching for a region and adding a new one
    # deliberately use different thresholds, because a wrong addition is a
    # fresh error an annotator has to find, which a wrong vouch is not.
    det_conf = min(a.corroborate_conf, a.recover_conf)
    # Class repair (repaired_class). Only on instances, so not on the semantic
    # path where one region is a whole class; only between classes the
    # detector is already asked to check; only into a label the job has. With
    # no detector loaded nothing is checked, so `checked` is empty and the two
    # lines after it stop before they reach for the detector's names.
    repair = panoptic and getattr(a, "repair_classes", True)
    checked = (check | strict) & set(label_map)
    ride = (repair and {"person", RIDER} <= checked
            and can_ride(detector.names, label_map))
    swap = (repair and set(TWO_WHEELERS) <= checked
            and set(TWO_WHEELERS) <= {fix(n) for n in detector.names.values()})
    renamed = {}
    verdicts = {}
    stray = 0
    recovered, unrecovered = [], []

    shapes, totals, rejected, scores = [], {}, {}, {}
    for f in frames:
        W, H = f["width"], f["height"]
        img = f["load"]()
        inputs = proc(images=img, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model(**inputs)
        regions = []
        if panoptic:
            res = proc.post_process_panoptic_segmentation(out, target_sizes=[(H, W)])[0]
            seg = res["segmentation"].cpu().numpy()
            for info in res["segments_info"]:
                regions.append((fix(id2label[info["label_id"]]), seg == info["id"]))
        else:
            up = torch.nn.functional.interpolate(out.logits, size=(H, W),
                                                 mode="bilinear", align_corners=False)
            lab = up.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            for i, name in enumerate(CITYSCAPES19):
                m = (lab == i)
                if m.any():
                    regions.append((name, m))

        det_by_class, det_persons, det_bikes = {}, [], []
        if detector is not None:
            got = detector.predict(np.array(img)[:, :, ::-1],
                                   conf=det_conf, verbose=False)[0]
            for bb in got.boxes:
                nm = to_bdd_name(fix(detector.names[int(bb.cls)]))
                box = [float(v) for v in bb.xyxy[0]]
                c = float(bb.conf)
                if c >= a.corroborate_conf:
                    det_by_class.setdefault(nm, []).append(box)
                if nm in ("pedestrian", "person"):
                    det_persons.append((box, c))
                elif nm in TWO_WHEELERS:
                    det_bikes.append((box, c, nm))

        vmaps = [j(img) for j in judges]
        cut = int(H * (1.0 - a.ignore_bottom)) if a.ignore_bottom > 0 else None
        # RESCUES ARE SETTLED BEFORE ANY REGION IS EMITTED. A rescued person
        # takes pixels the primary model gave to another class, so that
        # class's region has to give them up first. Emitting the regions
        # first left the walker's pixels under BOTH labels, bus and person,
        # 2,206 px on the fixtures, and the guideline forbids that outright
        # (line 56: two classes may not occupy one pixel).
        rescued, taken = [], np.zeros((H, W), dtype=bool)
        if (recover_judge is not None and "person" in label_map
                and (not a.wanted or "person" in a.wanted)):
            person_union = np.zeros((H, W), dtype=bool)
            for nm_r, mk_r in regions:
                # A rider is a person the segmenter DID outline. While only
                # "person" counted here, every rider the detector boxed was
                # reported as missed: 49 of the 58 "left to draw by hand"
                # lines on 36 street photos, measured 2026-11-21.
                if nm_r in ("person", RIDER):
                    person_union |= mk_r
            jperson = recover_judge(img) == CITYSCAPES19.index("person")
            for box, conf in find_orphans(person_union, det_persons,
                                          a.recover_conf):
                mk = recover_mask(box, jperson, a.recover_min_share)
                pieces = []
                if mk is not None:
                    mk = settle_rescue(mk, person_union | taken, cut)
                    pieces = mask_shapes(a.task, label_map["person"],
                                         f["index"], mk, a.min_area, a.epsilon)
                if not pieces:
                    # This also covers a mask big enough by pixel count whose
                    # outline still fell under min_area as a polygon. That
                    # person used to vanish without being reported.
                    unrecovered.append((f["index"], box, conf))
                    continue
                taken |= mk
                rescued.append((box, conf, pieces))
        frame_start = len(shapes)
        n = 0
        for seen, mask in regions:
            # `seen` is the segmenter's word for the region, `name` the class
            # it is written as. They differ only where the detector corrected
            # the class.
            name, thin = seen, False
            if (ride and seen == "person") or (swap and seen in TWO_WHEELERS):
                name, thin = repaired_class(seen, ck.mask_bbox(mask), det_persons,
                                            det_bikes, a.corroborate_conf)
            if a.wanted and name not in a.wanted:
                continue
            if name not in label_map:
                continue
            if cut is not None:
                mask = mask.copy()
                mask[cut:, :] = False
            if rescued:
                # A rescued person owns these pixels now; see above.
                mask = mask & ~taken
                if not mask.any():
                    continue
            if judges:
                # The vote is on the class the segmenter proposed, as it was
                # before any repair: the judges are segmenters with the same
                # habits, and a region must not be voted out for being renamed.
                agree = judge_region(seen, mask, vmaps)
                scores.setdefault(seen, []).append(agree)
                if agree < a.min_agreement:
                    rejected[seen] = rejected.get(seen, 0) + 1
                    continue
            verdict, score = region_verdict(name, ck.mask_bbox(mask),
                                            det_by_class, check, strict)
            if verdict == "drop":
                tally = verdicts.setdefault(name, {})
                tally["drop"] = tally.get("drop", 0) + 1
                continue
            if thin:
                # A class changed on evidence that wants a second look is
                # never written as confirmed, whatever the boxes say.
                verdict, score = "review", SCORE_REVIEW
            # One mask per region, or one polygon per piece of it; see
            # mask_shapes for what each costs.
            pieces = mask_shapes(a.task, label_map[name], f["index"], mask,
                                 a.min_area, a.epsilon)
            scored = [score] * len(pieces)
            if verdict == "confirmed" and a.task != "segmask":
                # Each polygon piece answers for itself; see piece_score.
                vouch = [bx for k in CORROBORATORS.get(name, ())
                         for bx in det_by_class.get(k, ())]
                scored = [piece_score(sh["points"], vouch) for sh in pieces]
                stray += sum(1 for s in scored if s == SCORE_REVIEW)
            for sh, sc in zip(pieces, scored):
                if sc is not None:
                    sh["score"] = sc
                shapes.append(sh)
                totals[name] = totals.get(name, 0) + 1
                n += 1
            # Tallied only for regions that actually produced a shape, so the
            # numbers printed are the numbers an annotator finds in CVAT. The
            # first version counted at verdict time and over-reported review
            # by one, a region that was then dropped as too small.
            if verdict != "unchecked" and pieces:
                tally = verdicts.setdefault(name, {})
                tally[verdict] = tally.get(verdict, 0) + 1
            if name != seen and pieces:
                moved = renamed.setdefault((seen, name), [0, 0])
                moved[0] += 1
                moved[1] += int(thin)
        for box, conf, pieces in rescued:
            for sh in pieces:
                # A recovery is new geometry from the second model, never the
                # primary one, so it always starts in review.
                sh["score"] = SCORE_REVIEW
                shapes.append(sh)
                totals["person"] = totals.get("person", 0) + 1
                n += 1
            recovered.append((f["index"], box, conf))
        # Draw order, so the export paints cars over the road they stand on
        # rather than the road over the cars. See layer_by_area.
        layer_by_area(shapes[frame_start:])
        print("  frame %3d  %-28s %3d %s"
              % (ck.frame_number(f), f["name"][-28:], n,
                 "masks" if a.task == "segmask" else "polygons"),
              file=sys.stderr)
    if recover_judge is not None:
        print("  missed persons: %d recovered from %s (score %.1f), %d left to "
              "draw by hand" % (len(recovered), a.recover_model, SCORE_REVIEW,
                                len(unrecovered)), file=sys.stderr)
        for fi, (xa, ya, xb, yb), c in unrecovered:
            print("    frame %d: the detector sees a person at (%d,%d)-(%d,%d), "
                  "conf %.2f, that no segmenter outlined" % (fi, xa, ya, xb, yb, c),
                  file=sys.stderr)
    for name in sorted(verdicts):
        v = verdicts[name]
        print("  %s: %d confirmed by the detector, %d left for review "
              "(score %.1f), %d dropped as unconfirmed"
              % (name, v.get("confirmed", 0), v.get("review", 0),
                 SCORE_REVIEW, v.get("drop", 0)), file=sys.stderr)
    for line in repair_notes(renamed):
        print("  " + line, file=sys.stderr)
    if stray:
        print("  %d piece(s) of confirmed regions left for review: no detector "
              "box holds them" % stray, file=sys.stderr)
    if stray or any(v.get("review") for v in verdicts.values()):
        print("  in CVAT, Filters -> Score < 0.5 shows exactly the regions "
              "to review", file=sys.stderr)
    if judges:
        tot_rej = sum(rejected.values())
        print("", file=sys.stderr)
        print("judge agreement per class (threshold %.2f)" % a.min_agreement, file=sys.stderr)
        print("  %-14s %4s %6s %6s %6s %7s" % ("class", "n", "min", "med", "max", "dropped"),
              file=sys.stderr)
        for k in sorted(scores, key=lambda k: -len(scores[k])):
            v = sorted(scores[k])
            print("  %-14s %4d %6.2f %6.2f %6.2f %7d"
                  % (k, len(v), v[0], v[len(v) // 2], v[-1], rejected.get(k, 0)),
                  file=sys.stderr)
        print("  total dropped: %d" % tot_rej, file=sys.stderr)
        flat = sorted(((v, k) for k, vs in scores.items() for v in vs))[:10]
        if flat:
            print("", file=sys.stderr)
            print("least agreed regions, check these first in CVAT:", file=sys.stderr)
            for v, k in flat:
                print("  %-14s agreement %.2f" % (k, v), file=sys.stderr)
    return shapes, totals


# COCO class names a judge emits, mapped onto the BDD names the job uses, so a
# COCO-trained judge can vote on a BDD-trained model's boxes.
COCO_TO_BDD = {"person": "pedestrian", "stop sign": "traffic sign"}


def to_bdd_name(n):
    return COCO_TO_BDD.get(n, n)


def job_label_name(raw, label_map):
    """COCO name -> the name this job actually has a label for. Pure.

    to_bdd_name renames some COCO classes to the BDD100K vocabulary, and
    person -> pedestrian is the one that bites: a job whose label is called
    "person" matched nothing, so every person was dropped and the "no label
    for ..." note never said so, because it was built from fix(n) while the
    filter used to_bdd_name(fix(n)). Prefer the BDD name when the job has it,
    fall back to the raw COCO name when the job has that instead.

    This lived inside adapter_bbox as a closure over label_map until
    2026-11-17, and adapter_tracking called it from outside that scope, so
    the tracking task raised NameError the moment it ran. Nothing caught it
    because the tracking unit tests stub the adapter out and the regression
    reported it as a refusal rather than a crash.
    """
    mapped = to_bdd_name(raw)
    if mapped in label_map:
        return mapped
    if raw in label_map:
        return raw
    # Same name, other spelling. fix() turns COCO's "traffic light" into the
    # Cityscapes "traffic_light", and BDD100K jobs spell it with a space, so
    # until 2026-11-20 every traffic light on such a job matched no label and
    # was dropped. Found on the Day 11 lots: yolo11n scored the lights at an
    # intersection 0.62 and 0.47 and none reached the output.
    for name in (mapped, raw):
        twin = label_twin(name)
        if twin in label_map:
            return twin
    return mapped


def label_twin(name):
    """The same label with spaces and underscores exchanged. Pure."""
    return name.replace("_", " ") if "_" in name else name.replace(" ", "_")


def both_spellings(names):
    """A set of label names widened with each one's twin, so "traffic light"
    in --classes also selects "traffic_light". Pure."""
    out = set()
    for n in names:
        out.add(n)
        out.add(label_twin(n))
    return out


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def judge_box(name, box, judge_boxes, thr):
    """Fraction of judges holding a box of the same class overlapping by >= thr."""
    if not judge_boxes:
        return 1.0
    hits = 0
    for jb in judge_boxes:
        if any(n == name and iou(box, xy) >= thr for n, xy in jb):
            hits += 1
    return hits / float(len(judge_boxes))


def box_score(agree):
    """CVAT score for a box from its judge agreement.

    Confirmed when at least half the judges hold the same box, review
    otherwise. Agreement is symmetric: the same pairs of boxes agree
    whichever detector proposes, so the roles decide only whose one-sided
    boxes get written. MEASURED twice.

    2026-11-16, yolo11n proposing and yolo11s judging on segtest: of 40 boxes
    the judge left 4 unconfirmed, and all 4 needed an annotator: an SUV
    called bus, the roof of a bus called car, a "bus" spanning an empty
    median, and a real pedestrian boxed from the head to the waist only. The
    detector's own confidence could not have found them; three of the four
    sat between 0.62 and 0.67.

    2026-11-22, both ways round on 50 photos, every one-sided box judged by
    eye: of the 68 boxes only yolo11n held, 38 were right; of the 199 only
    yolo11s held, 159 were. So yolo11s proposes now and yolo11n judges
    (default_judges). That changes what a review score says. It used to mark
    a box about as often wrong as right; now it marks a box only one detector
    saw, and about three in four of those are fine. On segtest it is 16 of 52
    boxes, 15 of them right.
    """
    return SCORE_CONFIRMED if agree >= 0.5 else SCORE_REVIEW


# --------------------------------------------------------------------------
# riders
# --------------------------------------------------------------------------

# BDD100K calls a person on a bicycle or motorcycle a rider. A COCO detector
# has no such word and says person for everyone, so on a job with a rider
# label every rider came out as pedestrian: 139 of 139 on the photos this was
# measured on (2026-11-21: the tool's fixtures, 36 street photos from the
# Day 8 lab and 250 COCO photos, each candidate judged by eye).
#
# The rule: a person is a rider when a two-wheeler box sits under them in
# riding position (riding(), below). A box cannot tell a rider from someone
# standing right behind a parked bike, so the call comes in two strengths,
# by the confidence of the surest two-wheeler the person is on.
#   RIDER_FLOOR  under this a two-wheeler box is no evidence at all. At 0.10
#                and 0.05 the rule began calling people riders over phantom
#                bikes: a pair of patterned trousers, two walkers in black.
#   RIDER_SURE   from here up, and with the judge agreeing, the call stands.
#                Under it the box is scored for review. The surest two-wheeler
#                under any pedestrian wrongly called a rider scored 0.43.
# With yolo11s proposing and yolo11n judging, the default since 2026-11-22,
# of 156 riders: 70 confirmed and no pedestrian among them, 49 more labelled
# rider and flagged for review along with 5 pedestrians, 37 left as
# pedestrian because no two-wheeler was boxed under them. The other way
# round, as first measured: 52, 42 with 5 pedestrians, and 45, of 139.
# Thresholds chosen on one half of the street photos gave no confirmed error
# on the other half.
RIDER = "rider"
TWO_WHEELERS = ("bicycle", "motorcycle")
PERSON_LIKE = ("pedestrian", "person", RIDER)
RIDER_FLOOR = 0.15
RIDER_SURE = 0.50


def riding(person, bike):
    """Is the person box on the two-wheeler box? Both [x1, y1, x2, y2]. Pure.

    Four things, each read off the riders measured. The boxes share at least
    half the width of the narrower one. The person's head is above the bike's
    top. The person's box ends inside the bike's height: at least 15% down
    from its top, and no more than 5% below its bottom, because a pedestrian
    in front of a bike stands lower than its wheels. And the person is 0.8 to
    2.2 times as tall as the bike, which keeps out someone far behind a near
    bike and someone near in front of a far one.
    """
    px1, py1, px2, py2 = person
    mx1, my1, mx2, my2 = bike
    pw, ph, mw, mh = px2 - px1, py2 - py1, mx2 - mx1, my2 - my1
    if min(pw, ph, mw, mh) <= 0:
        return False
    if min(px2, mx2) - max(px1, mx1) < 0.5 * min(pw, mw):
        return False
    if not py1 < my1:
        return False
    if py2 < my1 + 0.15 * mh or py2 > my2 + 0.05 * mh:
        return False
    return 0.8 <= ph / mh <= 2.2


def rider_evidence(person, bikes):
    """How sure it is that this person is riding: the confidence of the surest
    two-wheeler they are on, or 0.0. Pure. bikes is [(box, confidence)]."""
    return max([c for box, c in bikes if c >= RIDER_FLOOR and riding(person, box)] or [0.0])


def can_ride(names, label_map):
    """Should people on two-wheelers be called riders, for this detector on
    this job? Pure. names is the detector's {class id: name}.

    Only when the job has a rider label to write to, the detector has no rider
    class of its own (one trained on BDD100K does, and knows better than a box
    rule), and it can see both people and two-wheelers.
    """
    have = {fix(n) for n in names.values()}
    return (RIDER in label_map and RIDER not in have and "person" in have
            and any(t in have for t in TWO_WHEELERS))


def named_boxes(res, names, conf, label_map, ride):
    """One detector's boxes on one frame as [(label name, box, rider evidence)].

    Boxes under `conf` are left out. With `ride`, the frame was predicted down
    to RIDER_FLOOR: a two-wheeler under `conf` is never written as a shape,
    but it still counts as evidence that the person above it is riding.
    """
    boxes = [(fix(names[int(b.cls)]), [float(v) for v in b.xyxy[0]], float(b.conf))
             for b in res.boxes]
    bikes = [(xy, c) for raw, xy, c in boxes if raw in TWO_WHEELERS] if ride else []
    out = []
    for raw, xy, c in boxes:
        if c < conf:
            continue
        name, evidence = job_label_name(raw, label_map), 0.0
        if raw == "person":          # with the rule off no two-wheelers were gathered
            evidence = rider_evidence(xy, bikes)
            if evidence:
                name = RIDER
        out.append((name, xy, evidence))
    return out


def judge_seen(name, box, judge_boxes, thr):
    """Fraction of judges holding a box of the same OBJECT overlapping by >= thr.

    judge_box asks for the same class. For a person that is too strict once
    riders exist: the proposer's rider and a judge's pedestrian are one person
    the two disagree about, and --min-agreement must not delete a real person
    over that. So pedestrian, person and rider count as one object here, and
    the disagreement about the class only sends the box to review.
    """
    if name not in PERSON_LIKE:
        return judge_box(name, box, judge_boxes, thr)
    if not judge_boxes:
        return 1.0
    hits = sum(1 for jb in judge_boxes
               if any(n in PERSON_LIKE and iou(box, xy) >= thr for n, xy in jb))
    return hits / float(len(judge_boxes))


# --------------------------------------------------------------------------
# class repair in seg
# --------------------------------------------------------------------------

# The segmenter learned its classes on Cityscapes, German streets. On street
# photos full of scooters it writes many of them as bicycle and most of the
# people riding them as person. MEASURED 2026-11-21 on 70 photos, 36 of them
# busy street scenes from the Day 8 lab, every region below judged by eye:
#   two-wheelers  of 48 bicycle regions that only a detector motorcycle box
#                 covered, 44 were scooters or motorbikes. No motorcycle
#                 region needed the opposite change.
#   people        of 160 riders the segmenter called 99 person and 61 rider.
#                 Where it did say rider it was right 61 times in 62.
# The detector is a second opinion that is right about both, so these two
# classes are corrected from it and nothing else is touched.
#
# TWO-WHEELERS. A bicycle or motorcycle region is written as the other kind
# when a detector box of that kind covers it (confidence RIDER_FLOOR or more)
# and no box of its own kind does. 42 of the 44 put right and 2 made wrong,
# both pedal cyclos the detector calls motorcycle at 0.66 and 0.72. Confidence
# does not tell those apart, so EVERY such change is scored for review. "No
# box of its own kind" is there for a reason: a motorbike parked behind a
# bicycle sits inside the bicycle's box, and letting the surest covering box
# speak turned that correct motorcycle into a bicycle.
#
# PEOPLE. A person region is matched to the detector person whose box overlaps
# the region's box most, and that person is asked the bbox question,
# rider_evidence(). The fit has to reach REPAIR_MATCH as IoU. Under 0.3 a
# woman standing behind a rider took his box and came out a sure rider, and
# scraps of a vendor walking her bicycle followed. Of the 99 riders called
# person: 35 written rider on sure evidence with no pedestrian among them, 38
# more on thin evidence along with 7 pedestrians and scored for review, 26
# left as person.
#
# On 250 COCO photos, another world with real bicycles in it, the two rules
# together changed 5 of 686 person, bicycle and motorcycle regions: 4 right,
# and 1 pedestrian among parked scooters called rider on thin evidence. No
# real bicycle was renamed.
# NOT MEASURED: the course's own frames. And 117 more person regions near a
# two-wheeler were never judged, because no rule reaches them, so "26 left"
# is a floor.
REPAIR_MATCH = 0.3


def two_wheeler_class(name, box, det_bikes, floor):
    """The class a bicycle or motorcycle region is written as. Pure.

    `box` is the region's inclusive pixel box, det_bikes is
    [(box, confidence, class)] and `floor` the vouching floor. The other
    kind's name comes back when a box of that kind covers the region and no
    box of the region's own kind does; otherwise `name`.
    """
    if name not in TWO_WHEELERS or box is None:
        return name
    other = TWO_WHEELERS[1 - TWO_WHEELERS.index(name)]
    own = [b for b, c, k in det_bikes if k == name and c >= floor]
    if corroboration(box, own) >= 0.5:
        return name
    theirs = [b for b, c, k in det_bikes if k == other and c >= max(floor, RIDER_FLOOR)]
    return other if corroboration(box, theirs) >= 0.5 else name


def region_rider_evidence(box, det_persons, det_bikes, floor):
    """How sure it is that a person region is someone riding, or 0.0. Pure.

    The region (inclusive pixel box) is matched to the detector person,
    [(box, confidence)], whose box overlaps it most; the two must reach
    REPAIR_MATCH as IoU. That person's rider_evidence() is the answer.
    """
    if box is None:
        return 0.0
    l, t, r, b = box
    mine = [l, t, r + 1, b + 1]          # inclusive pixel box -> continuous extent
    fit, who = 0.0, None
    for pbox, c in det_persons:
        if c >= floor and iou(mine, pbox) > fit:
            fit, who = iou(mine, pbox), pbox
    if who is None or fit < REPAIR_MATCH:
        return 0.0
    return rider_evidence(who, [(bx, c) for bx, c, _ in det_bikes])


def repaired_class(name, box, det_persons, det_bikes, floor):
    """The class a segmenter region is written as, and whether the change is
    one to look at again: (class, thin). Pure.

    A person on a two-wheeler becomes rider, thin when the evidence is under
    RIDER_SURE. A bicycle or motorcycle that only the other kind of box
    covers becomes that kind, always thin. Anything else comes back as it was.
    """
    if name == "person":
        evidence = region_rider_evidence(box, det_persons, det_bikes, floor)
        if evidence:
            return RIDER, evidence < RIDER_SURE
        return name, False
    other = two_wheeler_class(name, box, det_bikes, floor)
    return other, other != name


def repair_notes(renamed):
    """The lines that say what class repair changed. Pure.

    renamed is {(the segmenter's class, the class written): [regions, thin]}.
    """
    out = []
    riders = renamed.get(("person", RIDER))
    if riders:
        out.append("%d person region(s) on a two-wheeler written as rider, %d of them "
                   "on thin evidence and scored %.1f for review"
                   % (riders[0], riders[1], SCORE_REVIEW))
    swaps = sorted((k, v[0]) for k, v in renamed.items() if k[0] in TWO_WHEELERS)
    if swaps:
        out.append("%d two-wheeler region(s) written as the class the detector saw (%s), "
                   "scored %.1f for review"
                   % (sum(n for _, n in swaps),
                      ", ".join("%d %s to %s" % (n, was, now) for (was, now), n in swaps),
                      SCORE_REVIEW))
    return out


def frame_list(numbers, show=10):
    """Frame numbers as text: the first `show` of them, then how many more. Pure."""
    listed = ", ".join(str(n) for n in numbers[:show])
    if len(numbers) > show:
        listed += " and %d more" % (len(numbers) - show)
    return listed


def dropped_note(lost):
    """One line for detections whose class has no label in the job, or None.
    Pure. `lost` is class name -> how many were thrown away.

    This used to be a list of every class the model knows and the job lacks,
    printed before the first frame. With COCO weights that is some seventy
    names on every run, banana and toothbrush among them. What a reader needs
    is what was actually thrown away, most frequent first.
    """
    if not lost:
        return None
    parts = ", ".join("%s %d" % kv for kv in sorted(lost.items(), key=lambda kv: (-kv[1], kv[0])))
    return ("note: %d detection(s) of a class with no label here were dropped: %s"
            % (sum(lost.values()), parts))


# --------------------------------------------------------------------------
# the recording car
# --------------------------------------------------------------------------

# A dashcam films over its own bonnet, or over its dashboard through the
# glass, and a COCO detector calls that band along the bottom of the frame a
# car. MEASURED 2026-11-22 on 22 BDD100K frames (6 from the Day 3 lab, 16 from
# the Day 11 lab), every frame looked at: the recording car shows on 16 of
# them. yolo11s boxed it as car on 4, at 0.30 to 0.63, and yolo11n held the
# same box on 2 of the 4, so two went out as confirmed.
#
# The course's guideline for boxes has no rule for the recording car. What it
# does say is that a case with no rule goes to review and that nobody invents
# one (its issue type UNCERTAIN_SCOPE, and the reviewer's line on escalation),
# and the course's road guideline says the car's own body is not labelled. So
# the box is kept, scored for review whatever a judge said, and the run names
# the frames. Deleting it would be this tool inventing the rule.
#
# The box is told by where it sits, as shares of the frame:
#   OWN_CAR_WIDE  it runs at least this much of the width. The six boxes the
#                 two detectors drew on a bonnet were 0.98 to 1.00 wide. The
#                 widest real object on 93 pictures was a lorry at 0.86, and
#                 that one filled the frame's height as well.
#   OWN_CAR_GAP   its bottom edge is within this of the frame's bottom (0.007
#                 to 0.017 measured).
#   OWN_CAR_TOP   its top edge is below this, so it lies in the lower half
#                 (0.73 to 0.83 measured).
# Asked down to a confidence of 0.05, the two detectors drew 5,041 boxes on
# those 93 pictures. The rule picked 18 of them: every one was on a recording
# car, 12 different cars in all, and it picked no other box.
# NOT MEASURED: the course's own frames; a camera on a motorbike or in a lorry
# cab, whose own parts may not run the whole width; and --task tracking, where
# the same box would become a track (there is no dashcam video on this
# machine). The three numbers were set after every example had been looked
# at, so no picture was held back to test them on.
OWN_CAR_WIDE = 0.9
OWN_CAR_GAP = 0.03
OWN_CAR_TOP = 0.5
OWN_CAR = ("a box along the bottom of the frame looks like the recording car's own bonnet; "
           "the box guideline has no rule for it, so delete it or ask the mentor")


def own_car_box(box, width, height):
    """Does this box sit where the recording car's own bonnet does? Pure.

    `box` is [x1, y1, x2, y2] in the pixels of a frame `width` by `height`.
    True when it runs OWN_CAR_WIDE of the width, reaches the bottom edge and
    starts in the lower half. The class is not asked: whatever a detector
    calls that band, it is not traffic.
    """
    x1, y1, x2, y2 = box
    if width <= 0 or height <= 0:
        return False
    return (x2 - x1 >= OWN_CAR_WIDE * width and y2 >= (1.0 - OWN_CAR_GAP) * height
            and y1 >= OWN_CAR_TOP * height)


def own_car_note(own):
    """One line for the boxes that sit on the recording car. Pure.
    `own` is {frame number: how many such boxes the frame got}."""
    frames = sorted(own)
    return ("  %d box(es) on %d frame(s) run along the bottom of the frame from side to side, "
            "as the recording car's own bonnet does: frame %s. Scored %.1f for review whatever "
            "the judge said. The course's box guideline has no rule for the recording car, so "
            "delete them or ask the mentor; --report lists these frames as suspect"
            % (sum(own.values()), len(frames), frame_list(frames), SCORE_REVIEW))


def adapter_bbox(frames, label_map, a):
    from ultralytics import YOLO
    model = YOLO(resolve_weights(a.model, a.trust_weights))
    names = model.names
    judges = [YOLO(resolve_weights(m, a.trust_weights)) for m in a.ensemble]
    if judges:
        print("%d judge detector(s): %s" % (len(judges), ", ".join(a.ensemble)), file=sys.stderr)
    else:
        print("no judge detector, so boxes carry no review score; "
              "leave --ensemble out and the registry's judge checks them",
              file=sys.stderr)
    # Only a class every judge can NAME gets a verdict. A box whose class the
    # judges have no word for (rider, say, under a COCO judge) could never be
    # confirmed, so it would land in review whatever the box was like, and
    # under --min-agreement it would be deleted for the same non-reason.
    def job_name(raw):
        # The rule itself is job_label_name, at module level, because
        # adapter_tracking needs it too and a closure is invisible from there.
        return job_label_name(raw, label_map)

    # People on two-wheelers become riders where that applies (see RIDER_FLOOR).
    # Each detector is asked on its own, and one that can call riders can also
    # vote on them.
    riders_on = getattr(a, "riders", True)
    ride = riders_on and can_ride(names, label_map)
    judge_rides = [riders_on and can_ride(j.names, label_map) for j in judges]
    vocab = (set.intersection(*[{job_name(fix(n)) for n in j.names.values()}
                                | ({RIDER} if rides else set())
                                for j, rides in zip(judges, judge_rides)])
             if judges else set())
    shapes, totals, rejected, scores, lost = [], {}, {}, {}, {}
    verdicts = {"confirmed": 0, "review": 0, "unchecked": 0}
    riders = thin = 0
    own = {}                               # frame number -> boxes on the recording car
    for f in frames:
        img = np.array(f["load"]())[:, :, ::-1]          # PIL RGB -> cv2 BGR
        # Asked down to RIDER_FLOOR where riders are being looked for, so a
        # faint two-wheeler can be seen. Boxes at a.conf or more come out the
        # same either way: measured identical on all 106 fixture frames.
        res = model.predict(img, conf=min(a.conf, RIDER_FLOOR) if ride else a.conf,
                            verbose=False)[0]
        judge_boxes = []
        for j, rides in zip(judges, judge_rides):
            jr = j.predict(img, conf=min(a.conf, RIDER_FLOOR) if rides else a.conf,
                           verbose=False)[0]
            judge_boxes.append([(jn, xy) for jn, xy, _ in
                                named_boxes(jr, j.names, a.conf, label_map, rides)])
        n = 0
        for name, (x1, y1, x2, y2), evidence in named_boxes(res, names, a.conf, label_map, ride):
            if a.wanted and name not in a.wanted:
                continue
            if name not in label_map:
                lost[name] = lost.get(name, 0) + 1
                continue
            score = None
            if judges and name in vocab:
                agree = judge_box(name, [x1, y1, x2, y2], judge_boxes, a.iou_match)
                scores.setdefault(name, []).append(agree)
                if judge_seen(name, [x1, y1, x2, y2], judge_boxes, a.iou_match) < a.min_agreement:
                    rejected[name] = rejected.get(name, 0) + 1
                    continue
                score = box_score(agree)
            if evidence:
                riders += 1
                if evidence < RIDER_SURE:
                    # A rider on thin evidence is worth a look whatever a judge said.
                    thin += 1
                    score = SCORE_REVIEW
            if own_car_box([x1, y1, x2, y2], img.shape[1], img.shape[0]):
                # Not traffic, and a judge that holds the same box has only made
                # the same mistake: its agreement confirms nothing here.
                number = ck.frame_number(f)
                if number not in own:
                    note(a, f, "suspect", OWN_CAR)
                own[number] = own.get(number, 0) + 1
                score = SCORE_REVIEW
            sh = ck.rectangle(label_map[name], f["index"], x1, y1, x2, y2)
            if score is not None:
                sh["score"] = score
                verdicts["confirmed" if score == SCORE_CONFIRMED else "review"] += 1
            elif judges:
                verdicts["unchecked"] += 1
            shapes.append(sh)
            totals[name] = totals.get(name, 0) + 1
            n += 1
        print("  frame %3d  %-28s %3d boxes" % (ck.frame_number(f), f["name"][-28:], n),
              file=sys.stderr)
    if lost:
        print(dropped_note(lost), file=sys.stderr)
    if riders:
        print("  %d person(s) on a two-wheeler labelled rider, %d of them on thin evidence "
              "and scored %.1f for review" % (riders, thin, SCORE_REVIEW), file=sys.stderr)
    if own:
        print(own_car_note(own), file=sys.stderr)
    if judges:
        report_agreement(scores, rejected, a.min_agreement)
        print("  boxes: %d confirmed by a judge, %d left for review (score %.1f), "
              "%d of a class no judge can name"
              % (verdicts["confirmed"], verdicts["review"], SCORE_REVIEW,
                 verdicts["unchecked"]), file=sys.stderr)
        if verdicts["review"]:
            print("  in CVAT, Filters -> Score < 0.5 shows exactly the boxes "
                  "to review", file=sys.stderr)
    return shapes, totals


def judge_skeleton(pts, judge_sets, tol_frac):
    """How closely do the judges place the same person's joints?

    For each judge, find its nearest skeleton (smallest mean joint distance) and
    measure that distance against the subject's own bounding-box diagonal, so the
    score does not depend on how big the person is in frame. 1.0 means the judges
    put every joint essentially where the primary did; 0.0 means they disagree by
    more than tol_frac of the person's size, or found nobody there at all.
    """
    if not judge_sets:
        return 1.0
    arr = np.asarray(pts, dtype=np.float32)
    w = float(arr[:, 0].max() - arr[:, 0].min())
    h = float(arr[:, 1].max() - arr[:, 1].min())
    diag = max((w * w + h * h) ** 0.5, 1.0)
    tol = tol_frac * diag
    out = []
    for js in judge_sets:
        best = None
        for other in js:
            o = np.asarray(other, dtype=np.float32)
            if o.shape != arr.shape:
                continue
            d = float(np.mean(np.linalg.norm(o - arr, axis=1)))
            if best is None or d < best:
                best = d
        out.append(0.0 if best is None else max(0.0, 1.0 - best / tol))
    return float(np.mean(out))


# Fewest joints seen for a figure to be kept, shared by pose and skeleton.
# B18, 2026-11-16: 5 was checked on 140 COCO photos it was never tuned on.
# It dropped 13 figures; the 6 with 0-2 joints were slivers at the frame edge
# and a pair of arms, but all 7 with 3-4 joints were real partial people,
# among them a man seen from behind (box 0.94; eye, ear and shoulder in the
# right place), legs below a curtain and a person at the frame edge. At 3 the
# fixtures change nothing: their only small figures are the raised fist (1
# joint) and the sliver leaving panseq (0), and both are still dropped.
DEFAULT_MIN_JOINTS = 3


def joints_seen(person_xy, person_conf, kp_conf):
    """Which of one person's joints did the pose model actually see?

    CONFIDENCE IS THE ONLY SIGNAL. For a joint it cannot see, the model still
    writes a plausible coordinate with a low score, never (0, 0): the knees
    of a waist-up portrait come back ON the jacket. First measured on
    yolo11n-pose (out-of-frame knees and ankles 0.000 to 0.022, real joints
    0.75 to 0.999). Re-measured on yolo11x-pose, the default, over every
    fixture with people and labelled by eye (B15, 2026-11-16): joints that are
    not in the picture (knees below the frame, the face of someone walking
    away, an 8 px sliver at the frame edge) scored 0.00 to 0.39, and hidden
    joints a person can still place (hips under a jacket, an ear under hair)
    0.41 to 0.98. 0.5 is the precision side of that narrow gap: it removes
    every invented joint found, and with them two hidden hips at 0.41 and
    0.48. The (0, 0) test is defensive, for models that do emit zeros; it
    fired on none of these fixtures.

    Shared by pose and skeleton so the two tasks never disagree about which
    joints a person has.
    """
    seen = []
    for j in range(len(person_xy)):
        x, y = float(person_xy[j][0]), float(person_xy[j][1])
        c = float(person_conf[j]) if person_conf is not None else 1.0
        seen.append(not (c < kp_conf or (x == 0.0 and y == 0.0)))
    return seen


def adapter_pose(frames, label_map, a):
    from ultralytics import YOLO
    model = YOLO(resolve_weights(a.model, a.trust_weights))
    judges = [YOLO(resolve_weights(m, a.trust_weights)) for m in a.ensemble]
    if judges:
        print("%d judge model(s): %s" % (len(judges), ", ".join(a.ensemble)), file=sys.stderr)
    # One CVAT 'points' shape per detected person, carrying the joints the
    # model saw, in COCO order. A points shape has no per-point visibility,
    # so a hidden joint can only be left out or invented, and B15 measured
    # what inventing costs: 84 of 323 points on the fixtures marked joints
    # that are not in the picture, every one of which an annotator would
    # have to find and delete. Leaving them out means a point's place in the
    # list no longer names its joint; `skeleton` keeps every joint by name and
    # marks the hidden ones outside, so use it when that matters.
    target = a.point_label or POINT_TASK_LABEL["pose"]
    if target not in label_map:
        raise SystemExit(
            "this job has no label called %r. Labels here: %s\n"
            "Pass --point-label to pick the one that holds the keypoints."
            % (target, ", ".join(sorted(label_map))))
    shapes, totals, rejected, scores = [], {}, {}, {}
    dropped = hidden = 0
    # NO INPUT SIZE IS PASSED, ON PURPOSE (backlog P6, measured 2026-11-21 on
    # 66 photos). The model looks at 640 on the long side. A larger size finds
    # more small people (217 figures at 640, 348 at 1280) and takes close-up
    # people apart: the two close-up fixtures go from whole figures of 13 and
    # 11 joints to scraps of 3 and 4, and the figure count stays 2 while that
    # happens. Close-ups are what the course's pose job is made of, and its
    # guideline wants one skeleton, the driver's. regress.py counts the joints
    # seen for this reason. skeleton makes the same call for the same reason.
    for f in frames:
        img = np.array(f["load"]())[:, :, ::-1]
        res = model.predict(img, conf=a.conf, verbose=False)[0]
        judge_sets = []
        for j in judges:
            jr = j.predict(img, conf=a.conf, verbose=False)[0]
            judge_sets.append([[(float(x), float(y)) for x, y in kp]
                               for kp in (jr.keypoints.xy if jr.keypoints is not None else [])])
        n = 0
        kp = res.keypoints
        if kp is not None and kp.xy is not None:
            confs = kp.conf
            for i, person in enumerate(kp.xy):
                pts = [(float(x), float(y)) for x, y in person]
                if not pts:
                    continue
                seen = joints_seen(person, confs[i] if confs is not None else None,
                                   a.kp_conf)
                # At least one point, whatever --min-joints says: CVAT has no
                # use for a points shape with nothing in it.
                if sum(seen) < max(a.min_joints, 1):
                    dropped += 1
                    continue
                if judges:
                    # Judged on all 17: judge_skeleton pairs joints by position.
                    agree = judge_skeleton(pts, judge_sets, a.kp_tol)
                    scores.setdefault(target, []).append(agree)
                    if agree < a.min_agreement:
                        rejected[target] = rejected.get(target, 0) + 1
                        continue
                kept = [p for p, s in zip(pts, seen) if s]
                hidden += len(pts) - len(kept)
                shapes.append(ck.points(label_map[target], f["index"], kept))
                totals[target] = totals.get(target, 0) + 1
                n += 1
        print("  frame %3d  %-28s %3d skeletons" % (ck.frame_number(f), f["name"][-28:], n),
              file=sys.stderr)
    if dropped:
        print("  %d figure(s) had fewer than %d joints the model could see and were dropped"
              % (dropped, a.min_joints), file=sys.stderr)
    if shapes:
        print("  %d hidden joint(s) left out of %d figure(s), scored below --kp-conf %.2f"
              % (hidden, len(shapes), a.kp_conf), file=sys.stderr)
    if judges:
        report_agreement(scores, rejected, a.min_agreement)
    return shapes, totals




# --------------------------------------------------------------------------

# MediaPipe task bundles, fetched on demand from Google's official model store.
MEDIAPIPE_MODELS = {
    "face": ("face_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task"),
    "hand": ("hand_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task"),
    "body": ("pose_landmarker_heavy.task",
             "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"),
}


def ensure_mediapipe_model(kind):
    """Download the .task bundle once into models/ beside this script."""
    import urllib.request
    fname, url = MEDIAPIPE_MODELS[kind]
    d = os.path.join(HERE, "models")
    os.makedirs(d, exist_ok=True)
    dest = os.path.join(d, fname)
    if not os.path.exists(dest):
        print("fetching %s from storage.googleapis.com" % fname, file=sys.stderr)
        urllib.request.urlretrieve(url, dest)
    return dest


LITERT_MODELS = {
    "twinlite": ("twinlite.tflite",
                 "https://huggingface.co/litert-community/TwinLiteNet-LiteRT/"
                 "resolve/main/twinlite.tflite"),
}


def ensure_litert_model(kind):
    """Fetch a .tflite once into models/. A flatbuffer, so loading runs no code."""
    import urllib.request
    fname, url = LITERT_MODELS[kind]
    d = os.path.join(HERE, "models")
    os.makedirs(d, exist_ok=True)
    dest = os.path.join(d, fname)
    if not os.path.exists(dest):
        print("fetching %s" % fname, file=sys.stderr)
        urllib.request.urlretrieve(url, dest)
    return dest


def _twinlite():
    """The TwinLiteNet interpreter, made and allocated without LiteRT's
    chatter. Both of its heads, lane lines and drivable area, start here."""
    from ai_edge_litert.interpreter import Interpreter
    tflite_path = ensure_litert_model("twinlite")     # a first-run download reports itself first
    with quiet_native():
        it = Interpreter(model_path=tflite_path)
        it.allocate_tensors()
    return it


# TwinLiteNet's area head is blocky: its edges come out in steps of about
# 8 px at the model's 640x360, and tracing them pixel by pixel gave polygons
# that looked like staircases. Each region's own mask is therefore blurred and
# cut again at one half, which rounds the steps and leaves a straight edge
# where it was, and the outline is simplified at 0.003 of its length.
#
# The blur is PER REGION on purpose. The first version blurred the whole
# score map, and regress.py caught it at once: on the dashcam fixture the ego
# lane and its two neighbours are separated only by the lane lines, a few
# pixels wide, so they fused into one region and the direct/alternative split
# was gone (3 areas became 1).
#
# MEASURED 2026-11-20 through this adapter on 13 road photos (dashcam frames
# and the owner's own lots): 3155 vertices -> 421, stair treads (axis-aligned
# edges under 12 px) 1214 -> 55, the same regions on 12 of the 13 (an aerial
# street shot lost one blocky patch that fell under --min-area once rounded),
# and the new areas overlap the old ones by 0.959 on average, 0.882 at worst.
# --area-blur 0 --area-epsilon 0.0007 restores the old outlines exactly.
DEFAULT_AREA_BLUR = 3.0
DEFAULT_AREA_EPSILON = 0.003


def smooth_region(region, sigma):
    """One region's boolean mask with its blocky edge rounded. Pure.

    A Gaussian blur of the 0/1 mask cut at one half: a straight edge stays
    where it was, a staircase becomes the line through its steps, and the
    region never grows past the midpoint of a gap to its neighbour, so two
    regions a lane line apart stay two. sigma 0 returns the mask untouched.
    """
    region = np.asarray(region, dtype=bool)
    if not sigma or sigma <= 0:
        return region
    soft = cv2.GaussianBlur(region.astype(np.float32), (0, 0), float(sigma))
    return soft > 0.5


def adapter_drivable(frames, label_map, a):
    """Drivable area from TwinLiteNet, split into direct and alternative.

    The network emits a BINARY drivable mask. BDD100K wants two classes, so the
    split here is a heuristic, not a prediction: the connected region touching the
    bottom centre of the frame is where the ego vehicle already is, hence
    area/direct; any separate region is area/alternative. Where the two areas
    physically touch they form one component and everything is called direct.
    That case is reported so it is visible rather than silent.
    """
    it = _twinlite()
    inp = it.get_input_details()[0]
    outs = it.get_output_details()
    need = ["area/direct", "area/alternative"]
    missing = [n for n in need if n not in label_map]
    if missing:
        raise SystemExit("this job has no label(s) %s. Labels here: %s"
                         % (", ".join(missing), ", ".join(sorted(label_map))))

    shapes, totals = [], {}
    single_component = 0
    for f in frames:
        W, H = f["width"], f["height"]
        img = np.array(f["load"]())
        x = cv2.resize(img, (640, 360)).astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]
        it.set_tensor(inp["index"], x)
        it.invoke()
        da = it.get_tensor(outs[0]["index"])[0]
        mask_small = da.argmax(0).astype(np.uint8)
        mask = cv2.resize(mask_small, (W, H), interpolation=cv2.INTER_NEAREST)
        # The blur is given at the model's 640-wide scale, so it means the
        # same thing on a 640 px photo and a 1920 px one.
        sigma = getattr(a, "area_blur", DEFAULT_AREA_BLUR) * W / 640.0

        n_cc, cc = cv2.connectedComponents(mask)
        # n_cc counts the background, so n_cc == 2 is exactly one real region.
        # n_cc == 1 means nothing drivable was found at all, which must not be
        # reported as "everything was called direct" - nothing was emitted.
        if n_cc == 2:
            single_component += 1
        # The ego lane is the drivable region nearest the camera in the centre of
        # the frame. Sampling the very bottom pixel does not work: on a dashcam
        # the bottom of every frame is dashboard or bonnet, never road. So scan
        # upward through the centre columns and take the first region found.
        #
        # Only regions large enough to actually be emitted may win that scan.
        # Without this the lowest speck wins on position alone and is then
        # discarded by min_area, so the frame ends up with no area/direct at all
        # while the real carriageway is labelled alternative. Measured on a clean
        # dashcam frame: a 132-pixel reflection on the bonnet beat the 44,348-pixel
        # lane ahead, and all three real regions came back alternative.
        sizes = np.bincount(cc.ravel(), minlength=n_cc)
        big_enough = sizes >= a.min_area
        big_enough[0] = False                      # component 0 is the background
        centre = cc[:, int(W * 0.35):int(W * 0.65)]
        ego = -1
        for row in range(H - 1, -1, -1):
            vals = centre[row]
            vals = vals[big_enough[vals]]
            if vals.size:
                ego = int(np.bincount(vals).argmax())
                break
        if ego < 0 and big_enough.any():
            # Nothing drivable in the centre columns, so the ego lane cannot be
            # identified. Say so instead of silently calling everything alternative.
            print("  NOTE: no drivable region in the centre columns of frame %d; "
                  "nothing labelled area/direct there." % f["index"], file=sys.stderr)

        n = 0
        for comp in range(1, n_cc):
            name = "area/direct" if comp == ego else "area/alternative"
            if a.wanted and name not in a.wanted:
                continue
            for pts in mask_to_polygons(smooth_region(cc == comp, sigma), a.min_area,
                                        getattr(a, "area_epsilon", DEFAULT_AREA_EPSILON)):
                shapes.append(ck.polygon(label_map[name], f["index"], pts))
                totals[name] = totals.get(name, 0) + 1
                n += 1
        print("  frame %3d  %-28s %3d areas (%d region(s))"
              % (ck.frame_number(f), f["name"][-28:], n, max(n_cc - 1, 0)), file=sys.stderr)

    if single_component:
        print("", file=sys.stderr)
        print("NOTE: %d of %d frames had one drivable region only, so everything there was "
              "called area/direct." % (single_component, len(frames)), file=sys.stderr)
        print("      direct vs alternative is a heuristic here, not a model output. Check it.",
              file=sys.stderr)
    return shapes, totals


# HandLandmarkerOptions' own default for detection, presence and tracking
# confidence, read from the installed mediapipe. A hand pass at this level is
# exactly what the hand task ran before B16.
MEDIAPIPE_DEFAULT_CONF = 0.5

# B16, measured 2026-11-16. Hands found per setting, every one looked at:
#   fixtures (5 visible hands): 0.5 finds 2, 0.4 finds 3, 0.3 and 0.2 find 4,
#     all with their 21 landmarks on the right fingers, and no setting down to
#     0.2 found a hand in the 28 frames without one. The fifth, a hand half
#     under a folded arm, is found at no setting.
#   keypoint lab, 140 COCO person photos: 0.5 emits 52 hands, 51 right (one
#     foot); 0.3 emits 72. Of its 20 extra, 2 duplicate a hand 0.5 already has
#     (box IoU 0.64 and 0.53, the only overlapping pairs; real neighbouring
#     hands overlapped at 0.00), and of the other 18, 16 are right, 1 has its
#     landmarks collapsed into a line and 1 is a face. 0.2 adds 36, only 26
#     right.
# So the 0.5 pass stays exactly as it was, and a pass at this setting may only
# ADD a hand nothing already overlaps, scored for review.
DEFAULT_HAND_CONF = 0.3

# The face detection and presence floor for the faceskel task. Measured on the
# ten reference frames of course job 2007, every one of which holds a face:
# mediapipe's own 0.5 finds 5 of them, 0.3 finds 7, and 0.1 finds the same 7
# while fitting them slightly worse. The three it never finds are not the
# smallest faces (a 56x55 face is found and a 159x144 one is not), so the
# misses look like pose rather than scale. The `face` task is untouched and
# still runs at mediapipe's default.
DEFAULT_FACE_CONF = 0.3


# --------------------------------------------------------------------------
# native log chatter
# --------------------------------------------------------------------------

# What MediaPipe and LiteRT print on every start. Measured 2026-11-21 on
# mediapipe 1.2.3: 24 of the 38 stderr lines of a hand run, 5 of 18 for face,
# 1 for drivable. No environment variable removes them: GLOG_minloglevel,
# TF_CPP_MIN_LOG_LEVEL and ABSL_MIN_LOG_LEVEL were each tried and the count
# stayed at 24. Only these shapes are dropped: an INFO line from LiteRT
# setting up or tearing down, the XNNPACK notice, the "logging before
# InitGoogle" banner, and a warning from one of four named source files. Any
# other line, and every error, is printed as it came.
NATIVE_NOISE = re.compile(
    rb"^(?:INFO: \[(?:environment|accelerator_registry|cpu_registry|compiled_model)\.cc:\d+\] "
    rb"|INFO: Created TensorFlow Lite XNNPACK delegate for CPU\."
    rb"|WARNING: Logging before InitGoogle\(\) is written to STDERR"
    rb"|W0000 \S+ +\d+ (?:inference_feedback_manager|face_landmarker_graph"
    rb"|inference_runner_litert|landmark_projection_calculator)\.cc:\d+\] )")
_NATIVE_LOCK = threading.RLock()


@contextlib.contextmanager
def quiet_native():
    """Run native model code with its start-up chatter kept off stderr.

    The chatter is written by C++ straight to file descriptor 2, where nothing
    in Python's logging can reach it. While this block runs, descriptor 2
    points at a temporary file. Afterwards the lines matching NATIVE_NOISE are
    dropped and the rest goes to the real stderr in the order it came. If the
    block raises, nothing is dropped.

    One thread at a time: descriptor 2 belongs to the whole process, so two
    threads swapping it at once could leave it pointing at a deleted file. A
    window opened inside another by the same thread swaps it once more and
    puts it back, which changes nothing.

    ANNOTATE_NATIVE_LOG=1 switches all of this off. Use it if a model ever
    dies without saying why, because a hard crash inside the block takes the
    captured lines with it.
    """
    if os.environ.get("ANNOTATE_NATIVE_LOG"):
        yield
        return
    with _NATIVE_LOCK:
        saved = tmp = None
        ready = False
        try:
            if sys.stderr is not None:
                sys.stderr.flush()
            saved = os.dup(2)
            tmp = tempfile.TemporaryFile()
            os.dup2(tmp.fileno(), 2)
            ready = True
        except (OSError, ValueError, AttributeError):
            # No usable descriptor 2 (a windowless host, a closed stream):
            # the block runs as it is.
            if tmp is not None:
                tmp.close()
            if saved is not None:
                os.close(saved)
        if not ready:
            yield
            return
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            try:
                if sys.stderr is not None:
                    sys.stderr.flush()
            except (OSError, ValueError):
                pass
            os.dup2(saved, 2)
            os.close(saved)
            tmp.seek(0)
            lines = tmp.read().splitlines(True)
            tmp.close()
            keep = lines if failed else [l for l in lines if not NATIVE_NOISE.match(l)]
            if keep:
                os.write(2, b"".join(keep))


class _Quiet(object):
    """A MediaPipe landmarker whose first call and whose end run quietly.

    All the chatter measured came at creation, on the first detect() and at
    tear-down. A second detect() printed nothing, so later calls go straight
    to the model and descriptor 2 is left alone while the frames are worked.
    """

    def __init__(self, det):
        self._det = det
        self._first = True

    def detect(self, image):
        if self._first:
            self._first = False
            with quiet_native():
                return self._det.detect(image)
        return self._det.detect(image)

    def close(self):
        det, self._det = self._det, None
        if det is not None:
            with quiet_native():
                det.close()
                del det                  # the native side goes inside the window

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._det, name)

    def __del__(self):
        try:
            self.close()
        except Exception:                # a finaliser must not raise
            pass


def _mp_landmarker(kind, limit, min_conf=None):
    """A landmarker for `kind`, made and later used without MediaPipe's chatter."""
    ensure_mediapipe_model(kind)         # a first-run download reports itself first
    with quiet_native():
        mp, det = _mp_landmarker_raw(kind, limit, min_conf)
    return mp, _Quiet(det)


def _mp_landmarker_raw(kind, limit, min_conf=None):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    base = mp_python.BaseOptions(model_asset_path=ensure_mediapipe_model(kind))
    if kind == "face":
        # Measured on the ten reference frames of course job 2007, where a
        # face is present on every one: the default 0.5 finds 5, and 0.3
        # finds 7. A 2x upscale added nothing at either floor, so the floor
        # is what matters here, not the resolution.
        kw = {}
        if min_conf is not None:
            kw = dict(min_face_detection_confidence=min_conf,
                      min_face_presence_confidence=min_conf)
        opts = vision.FaceLandmarkerOptions(base_options=base,
                                            num_faces=limit, **kw)
        return mp, vision.FaceLandmarker.create_from_options(opts)
    if kind == "hand":
        kw = {}
        if min_conf is not None:
            kw = dict(min_hand_detection_confidence=min_conf,
                      min_hand_presence_confidence=min_conf)
        opts = vision.HandLandmarkerOptions(base_options=base, num_hands=limit, **kw)
        return mp, vision.HandLandmarker.create_from_options(opts)
    opts = vision.PoseLandmarkerOptions(base_options=base, num_poses=limit)
    return mp, vision.PoseLandmarker.create_from_options(opts)


def _mp_adapter(kind, frames, label_map, a, default_label, attr):
    """Shared body for the mediapipe landmark adapters.

    MediaPipe returns coordinates normalised to 0..1, so they are scaled by the
    frame size here. One CVAT 'points' shape is emitted per detected subject,
    carrying every landmark that model produces.

    Hands get a second, more permissive pass (--hand-conf, see
    DEFAULT_HAND_CONF for the measurement). It can only add a hand that no
    hand already kept overlaps (landmark-box IoU 0.5), and what it adds is
    scored SCORE_REVIEW, so the hands MediaPipe's default finds come out
    exactly as before and the extra ones sort to the top of the review queue.
    """
    # Asked before any model loads: a wrong label used to cost the whole
    # start-up before it was mentioned.
    target = a.point_label or default_label
    if target not in label_map:
        raise SystemExit(
            "this job has no label called %r. Labels here: %s. "
            "Pass --point-label to choose one."
            % (target, ", ".join(sorted(label_map))))
    mp, det = _mp_landmarker(kind, a.max_subjects)
    extra = None
    if kind == "hand" and a.hand_conf < MEDIAPIPE_DEFAULT_CONF:
        extra = _mp_landmarker(kind, a.max_subjects, a.hand_conf)[1]
    shapes, totals = [], {}
    n_pts_seen = set()
    added = 0
    for f in frames:
        arr = np.array(f["load"]())
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
        res = det.detect(image)
        groups = getattr(res, attr, None) or []
        W, H = f["width"], f["height"]
        kept, n = [], 0
        for g in groups:
            pts = [(lm.x * W, lm.y * H) for lm in g]
            if not pts:
                continue
            n_pts_seen.add(len(pts))
            kept.append(landmark_box(pts))
            shapes.append(ck.points(label_map[target], f["index"], pts))
            totals[target] = totals.get(target, 0) + 1
            n += 1
        if extra is not None:
            for g in getattr(extra.detect(image), attr, None) or []:
                pts = [(lm.x * W, lm.y * H) for lm in g]
                if not pts:
                    continue
                box = landmark_box(pts)
                if any(iou(box, k) >= 0.5 for k in kept):
                    continue            # a hand already kept, found again
                kept.append(box)
                n_pts_seen.add(len(pts))
                sh = ck.points(label_map[target], f["index"], pts)
                sh["score"] = SCORE_REVIEW
                shapes.append(sh)
                totals[target] = totals.get(target, 0) + 1
                added += 1
                n += 1
        print("  frame %3d  %-28s %3d %s" % (ck.frame_number(f), f["name"][-28:], n, kind),
              file=sys.stderr)
    if extra is not None:
        print("  %d hand(s) found only below MediaPipe's default %.1f (--hand-conf %.2f), "
              "scored %.1f for review" % (added, MEDIAPIPE_DEFAULT_CONF, a.hand_conf,
                                          SCORE_REVIEW), file=sys.stderr)
    if n_pts_seen:
        print("landmarks per subject: %s" % sorted(n_pts_seen), file=sys.stderr)
    return shapes, totals


def landmark_box(pts):
    """The axis-aligned box around a set of landmarks, as (x1, y1, x2, y2)."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


# The label each keypoint task writes to when --point-label is not given. On a
# local folder there is no job to hold it, so main() adds it to the stand-in
# labels; until 2026-11-21 `--task face --images DIR` loaded its model and then
# stopped with "this job has no label called 'face'".
POINT_TASK_LABEL = {"pose": "person", "face": "face", "hand": "hand"}


def adapter_face(frames, label_map, a):
    return _mp_adapter("face", frames, label_map, a, POINT_TASK_LABEL["face"],
                       "face_landmarks")


def adapter_hand(frames, label_map, a):
    return _mp_adapter("hand", frames, label_map, a, POINT_TASK_LABEL["hand"],
                       "hand_landmarks")




# A job's frame paths say which track it belongs to: week1-bbox/... or week1-seg/...
TRACK_HINTS = {"bbox": "bbox", "seg": "seg"}


def frames_track(frames):
    """Which track a job belongs to, read from its frame paths, or None.

    Shared by check_track (which refuses a mismatch) and the guided mode
    (which only offers the tasks that match), so the two cannot disagree.
    """
    if not frames:
        return None
    folder = str(frames[0]["name"]).lower()
    for hint, track in TRACK_HINTS.items():
        if hint in folder:
            return track
    return None


def frames_wanted(frames, wanted):
    """Keep only these frame numbers, in the job's own order. Pure.

    --limit takes the first N, which is no use when the frames that need
    redoing are 2 and 13 of thirty. A number the job does not have is an
    error rather than a silent miss: asking for frame 30 of a 30-frame job
    is a typo, and running on nothing while reporting success is how a run
    gets believed.
    """
    # Numbers as CVAT shows them: on a job that is the second part of its
    # task those start at its first frame, not at 0.
    have = {ck.frame_number(f) for f in frames}
    missing = sorted(set(wanted) - have)
    if missing:
        raise SystemExit("this job has no frame %s. It has %d frame(s), %s..%s"
                         % (", ".join(str(m) for m in missing), len(frames),
                            min(have, default="-"), max(have, default="-")))
    keep = set(wanted)
    return [f for f in frames if ck.frame_number(f) in keep]


def check_track(frames, spec, task_name, force):
    """Refuse to push one track's classes into the other track's job.

    Task 94 carries all 32 labels because both guidelines' taxonomies were loaded
    into it, so nothing in CVAT stops segmentation classes landing in the bbox
    job. That is exactly the defect already in job 318: 101 shapes using labels
    the bbox guideline does not allow. The frame folder names tell us the track,
    so check it rather than trusting the label set.
    """
    want = spec.get("track")
    if not want or not frames:
        return
    found = frames_track(frames)
    if found is None or found == want:
        return
    if force:
        # The refusal below has always told people to pass --force-track, and
        # until 2026-11-16 the flag reached this function and was never read.
        print("WARNING: task %r belongs to the %r track and this job's frames are "
              "%r; going ahead because --force-track was given"
              % (task_name, want, found), file=sys.stderr)
        return
    print("REFUSED: task %r belongs to the %r track, but this job's frames are %r"
          % (task_name, want, found), file=sys.stderr)
    print("  frame path: %s" % frames[0]["name"], file=sys.stderr)
    print("  Pushing one track's classes into the other job is how job 318 ended up",
          file=sys.stderr)
    print("  with 101 out-of-taxonomy shapes. Pass --force-track if you are certain.",
          file=sys.stderr)
    raise SystemExit(2)


def mask_to_polylines(mask, min_pixels, step, epsilon_frac):
    """Turn a thin mask into ordered centre-line point lists.

    A lane line is long and thin, so tracing its contour would run up one side
    and back down the other. Instead each connected blob is scanned along its
    dominant axis and the mean of the perpendicular coordinate is taken, which
    gives the centre line. Mostly-vertical blobs are scanned by row, mostly
    horizontal ones (stop lines, crosswalks) by column.
    """
    out = []
    n_cc, cc = cv2.connectedComponents(mask.astype(np.uint8))
    for c in range(1, n_cc):
        ys, xs = np.nonzero(cc == c)
        if ys.size < min_pixels:
            continue
        h = int(ys.max() - ys.min())
        w = int(xs.max() - xs.min())
        pts = []
        if h >= w:
            for y in range(int(ys.min()), int(ys.max()) + 1, step):
                sel = xs[(ys >= y) & (ys < y + step)]
                if sel.size:
                    pts.append((float(sel.mean()), float(y) + step / 2.0))
        else:
            for x in range(int(xs.min()), int(xs.max()) + 1, step):
                sel = ys[(xs >= x) & (xs < x + step)]
                if sel.size:
                    pts.append((float(x) + step / 2.0, float(sel.mean())))
        if len(pts) < 2:
            continue
        arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
        peri = cv2.arcLength(arr, False)
        approx = cv2.approxPolyDP(arr, epsilon_frac * peri, False).reshape(-1, 2)
        if len(approx) >= 2:
            out.append(approx)
    return out


def adapter_lane(frames, label_map, a):
    """Lane markings from TwinLiteNet's second head, as polylines.

    The network says WHERE a lane marking is, never WHICH of the eight BDD
    categories it is. Nothing in any detector distinguishes single white from
    double yellow from road curb. So the class is required on the command line
    and every polyline gets it; a human still reclassifies each one.
    """
    choices = sorted(n for n in label_map if n.startswith("lane/"))
    target = a.lane_label
    if not target:
        raise SystemExit(
            "lane needs --lane-label: a detector cannot tell the 8 categories apart. "
            "This job offers: " + ", ".join(choices))
    if target not in label_map:
        raise SystemExit("no label %r in this job. Available: %s" % (target, ", ".join(choices)))

    it = _twinlite()
    inp = it.get_input_details()[0]
    outs = it.get_output_details()
    shapes, totals = [], {}
    for f in frames:
        W, H = f["width"], f["height"]
        img = np.array(f["load"]())
        x = cv2.resize(img, (640, 360)).astype(np.float32) / 255.0
        it.set_tensor(inp["index"], np.transpose(x, (2, 0, 1))[None, ...])
        it.invoke()
        ll = it.get_tensor(outs[1]["index"])[0].argmax(0).astype(np.uint8)
        mask = cv2.resize(ll, (W, H), interpolation=cv2.INTER_NEAREST)
        n = 0
        for pts in mask_to_polylines(mask, a.min_lane_pixels, a.lane_step, a.epsilon):
            shapes.append(ck.polyline(label_map[target], f["index"], pts))
            totals[target] = totals.get(target, 0) + 1
            n += 1
        print("  frame %3d  %-28s %3d polylines" % (ck.frame_number(f), f["name"][-28:], n),
              file=sys.stderr)
    if shapes:
        print("", file=sys.stderr)
        print("ALL %d polylines were labelled %s. The model cannot tell the categories "
              "apart; reclassify them in CVAT." % (len(shapes), target), file=sys.stderr)
    return shapes, totals


def print_registry(reg):
    print("%-9s %-10s %-12s %s" % ("task", "shape", "status", "model"))
    print("-" * 78)
    for name, t in reg.items():
        print("%-9s %-10s %-12s %s" % (name, t["shape"], t["status"],
                                       t["default_model"] or "(none found)"))
    print()
    for name, t in reg.items():
        print("%s - %s" % (name, t["label"]))
        print("   %s" % t["why"])
        if t.get("caveat"):
            print("   CAVEAT: %s" % t["caveat"])
        if t.get("opt_in_model"):
            print("   OPT-IN: --model %s --trust-weights (%s)"
                  % (t["opt_in_model"], t.get("opt_in_why") or ""))
    return 0


# --------------------------------------------------------------------------
# cuboid: monocular 3D detection, projected to an 8-corner CVAT image cuboid
# --------------------------------------------------------------------------

# MONO3D_NAMES, verbatim from the model repo utils/constants.py. These are
# nuScenes class names, so only six of the ten have a BDD equivalent.
MONO3D_NAMES = ["car", "truck", "bus", "trailer", "construction_vehicle",
                "pedestrian", "motorcycle", "bicycle", "traffic_cone", "barrier"]

MONO3D_TO_BDD = {"car": "car", "truck": "truck", "bus": "bus",
                 "pedestrian": "pedestrian", "motorcycle": "motorcycle",
                 "bicycle": "bicycle"}

# ImageNet statistics, verbatim from the model repo normalize_image().
MONO3D_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
MONO3D_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def intrinsics(w, h, hfov_deg):
    """Build a pinhole P2 for an image that carries no calibration.

    The model REQUIRES a 3x4 projection matrix as a second input; it is not
    optional. CVAT job frames ship no calibration, so this assumes a principal
    point at the image centre, square pixels and no skew, and derives the focal
    length from an assumed horizontal field of view. KITTI cameras sit near 81
    degrees (f = 721.5 at width 1242), which is where the default comes from.
    Metric depth is only ever as good as this guess, which is exactly why this
    adapter emits a PROJECTED cuboid rather than metric positions.
    """
    # Reject a field of view that cannot describe a camera. Without this the
    # bad values fail SILENTLY, which is worse than loudly: 0 raises an opaque
    # ZeroDivisionError, 180 yields a focal length of 4e-14 so every projection
    # collapses, and anything negative or above 180 yields a NEGATIVE focal
    # length, mirroring the image while still returning an ordinary-looking
    # matrix that nothing downstream can tell is wrong.
    if not 0.0 < hfov_deg < 180.0:
        raise SystemExit(
            "--hfov must be between 0 and 180 degrees, got %r. It is the "
            "camera's horizontal field of view; 81 matches KITTI." % hfov_deg)
    f = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[f, 0.0, w / 2.0, 0.0],
                     [0.0, f, h / 2.0, 0.0],
                     [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)


def vertical_edges(xyz, whl, theta):
    """The four vertical edges of a 3D box as (top, bottom) pairs, camera coords.

    KITTI camera convention: x right, y DOWN, z forward, and xyz is the box
    BOTTOM centre, so the top of the box sits at y - h. theta is yaw about the
    y axis. Each edge is returned with its own depth so the caller can decide
    which pair faces the camera, rather than this function having to be right
    about the sign convention of theta.
    """
    w, h, l = float(whl[0]), float(whl[1]), float(whl[2])
    cx, cy, cz = float(xyz[0]), float(xyz[1]), float(xyz[2])
    ct, st = math.cos(float(theta)), math.sin(float(theta))
    out = []
    for sl in (1.0, -1.0):
        for sw in (1.0, -1.0):
            ox, oz = sl * l / 2.0, sw * w / 2.0
            rx = ct * ox + st * oz
            rz = -st * ox + ct * oz
            out.append(((cx + rx, cy - h, cz + rz), (cx + rx, cy, cz + rz)))
    return out


def model_box_to_bottom(xyz, whl):
    """The mono3d model's box centre turned into the bottom centre vertical_edges wants.

    THE MODEL OUTPUTS THE GEOMETRIC CENTRE, not KITTI's bottom centre. Passing
    it straight through, as the first version did, put the bottom face at the
    middle of the car, so every projected cuboid floated half a car's height
    above its car: 21 px at 28 m on the dashcam fixture. MEASURED against two
    references the model does not share, its own 2D box and yolo11s's box for
    the same car: IoU with its own box 0.30-0.42 as the centre was read
    before, 0.62-0.90 read as the geometric centre, with the bottom edge
    landing within 0-3 px. KITTI's y points DOWN, so the bottom is h/2 lower.
    """
    return np.array([float(xyz[0]), float(xyz[1]) + float(whl[1]) / 2.0,
                     float(xyz[2])], dtype=np.float32)


def project_point(pt, P):
    """Pinhole projection. Returns None for anything at or behind the image plane."""
    v = P @ np.array([pt[0], pt[1], pt[2], 1.0], dtype=np.float32)
    if v[2] <= 1e-6:
        return None
    return (float(v[0] / v[2]), float(v[1] / v[2]))


def cuboid_corners(xyz, whl, theta, P):
    """Eight image-space corners in CVAT cuboid order, or None if unprojectable.

    CVAT cuboid.ts builds its four vertical edges as fl=[0,1], fr=[2,3],
    dr=[4,5], dl=[6,7], with index 0 of each edge the TOP point. The emitted
    order is therefore fl, fr, dr, dl, each top then bottom.

    Which opposing pair of faces counts as the front is settled here BY DEPTH
    and not by a yaw convention: the two vertical edges nearer the camera are
    the front pair, the farther two are dorsal, and within each pair the
    smaller image x is left. That makes the result independent of how the model
    defines the sign of theta, which is the detail most likely to be silently
    wrong.
    """
    proj = []
    for top, bot in vertical_edges(xyz, whl, theta):
        pt, pb = project_point(top, P), project_point(bot, P)
        if pt is None or pb is None:
            return None
        proj.append({"z": (top[2] + bot[2]) / 2.0,
                     "u": (pt[0] + pb[0]) / 2.0, "top": pt, "bot": pb})
    proj.sort(key=lambda e: e["z"])
    front = sorted(proj[:2], key=lambda e: e["u"])
    dorsal = sorted(proj[2:], key=lambda e: e["u"])
    fl, fr = front[0], front[1]
    dl, dr = dorsal[0], dorsal[1]
    pts = []
    for e in (fl, fr, dr, dl):
        pts.append(e["top"])
        pts.append(e["bot"])
    return pts


def mono3d_session(path):
    import onnxruntime as ort
    path = beside_script(path)
    if not path.lower().endswith(".onnx"):
        raise SystemExit("task cuboid needs an .onnx model, got %r" % path)
    if not os.path.exists(path):
        raise SystemExit("no such model file: %s" % path)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}
    if names != {"image", "P2"}:
        raise SystemExit("unexpected model inputs %s; expected image and P2"
                         % sorted(names))
    shape = sess.get_inputs()[0].shape
    return sess, int(shape[2]), int(shape[3])


def mono3d_detect(sess, ih, iw, img_rgb, hfov):
    """Run one frame. Returns (raw detections, P_full for projecting to pixels)."""
    h0, w0 = img_rgb.shape[:2]
    scale = min(ih / float(h0), iw / float(w0))
    he, we = int(h0 * scale), int(w0 * scale)
    canvas = np.zeros((ih, iw, 3), dtype=np.float32)
    canvas[:he, :we] = cv2.resize(img_rgb.astype(np.float32), (we, he),
                                  interpolation=cv2.INTER_LINEAR)
    blob = ((canvas / 255.0) - MONO3D_MEAN) / MONO3D_STD
    blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None], dtype=np.float32)
    # P_full projects into ORIGINAL pixels. The model is shown the resized
    # frame, so it gets rows 0:2 scaled, exactly as the reference repo does.
    P_full = intrinsics(w0, h0, hfov)
    P_in = P_full.copy()
    P_in[0:2, :] *= scale
    scores, boxes, cls = sess.run(None, {"image": blob,
                                         "P2": P_in[None].astype(np.float32)})
    out = []
    for i in range(len(boxes)):
        out.append({"score": float(scores[i]),
                    "name": MONO3D_NAMES[int(cls[i])],
                    # bottom centre, converted HERE, at the one place the
                    # model's own convention enters this file
                    "xyz": model_box_to_bottom(boxes[i][4:7], boxes[i][7:10]),
                    "whl": boxes[i][7:10],
                    # the model's own 2D box, in original pixels: an
                    # independent check on the projected cuboid
                    "box2d": [float(v) / scale for v in boxes[i][0:4]],
                    "theta": float(boxes[i][11])})
    return out, P_full


# Cuboid classes are BDD names; the detector check (CORROBORATORS) uses seg's.
CUBOID_CHECK_NAME = {"pedestrian": "person"}


def cuboid_box(pts, W, H):
    """Inclusive pixel box around a cuboid's eight projected corners, clipped."""
    us = [p[0] for p in pts]
    vs = [p[1] for p in pts]
    return (max(int(min(us)), 0), max(int(min(vs)), 0),
            min(int(max(us)), W - 1), min(int(max(vs)), H - 1))


def adapter_cuboid(frames, label_map, a):
    """Monocular 3D boxes, projected to CVAT's 2D cuboid layout.

    EVERY CUBOID GETS THE DETECTOR CHECK seg uses (B21, measured 2026-11-16 on
    27 cuboids over 7 dashcam frames, each looked at): the 15 a same-class
    yolo11s box covered were all real; the 12 it did not included all three
    clear errors (a hedge called car, a snowy kerb, a bus called car), two
    offset cuboids, three real cars the detector missed (one at 0.046, just
    under the 0.05 floor) and four too small to call. So an uncovered cuboid
    is kept and scored for review, not deleted, unless its class is strict.
    """
    sess, ih, iw = mono3d_session(a.model)
    check = set(a.corroborate_classes)
    strict = set(a.strict_classes)
    detector = None
    if check or strict:
        from ultralytics import YOLO
        detector = YOLO(resolve_weights(a.corroborate_model, a.trust_weights))
    print("mono3d %s | input %dx%d | hfov %.1f deg ASSUMED (job has no calibration)"
          % (os.path.basename(a.model), iw, ih, a.hfov), file=sys.stderr)
    nolabel = sorted(set(MONO3D_NAMES) - set(MONO3D_TO_BDD))
    print("note: %s are nuScenes-only classes with no BDD label; dropped"
          % ", ".join(nolabel), file=sys.stderr)
    print("note: emits the 2D PROJECTED cuboid layout. A 3D point-cloud job "
          "needs a different 16-float layout and must not use this.",
          file=sys.stderr)
    if a.ignore_bottom:
        print("ignoring the bottom %.0f%% of each frame" % (100.0 * a.ignore_bottom),
              file=sys.stderr)
    shapes, totals = [], {}
    drop = {"conf": 0, "class": 0, "geom": 0, "bottom": 0, "absurd": 0, "strict": 0}
    review = 0
    for f in frames:
        img = np.array(f["load"]())
        H0, W0 = img.shape[:2]
        dets, P_full = mono3d_detect(sess, ih, iw, img, a.hfov)
        det_by_class = {}
        if detector is not None:
            got = detector.predict(img[:, :, ::-1], conf=a.corroborate_conf,
                                   verbose=False)[0]
            for bb in got.boxes:
                nm = to_bdd_name(fix(detector.names[int(bb.cls)]))
                det_by_class.setdefault(nm, []).append([float(v) for v in bb.xyxy[0]])
        cutoff = img.shape[0] * (1.0 - a.ignore_bottom) if a.ignore_bottom else None
        n = 0
        for d in dets:
            if d["score"] < a.conf:
                drop["conf"] += 1
                continue
            name = MONO3D_TO_BDD.get(d["name"])
            if name is None or name not in label_map:
                drop["class"] += 1
                continue
            if a.wanted and name not in a.wanted:
                continue
            pts = cuboid_corners(d["xyz"], d["whl"], d["theta"], P_full)
            if pts is None:
                drop["geom"] += 1
                continue
            # A detection at very small depth projects to corners hundreds of
            # thousands of pixels wide. The maths is right and the shape is
            # still nonsense, and cuboid_corners cannot catch it because it is
            # not told the frame size. Measured: a box 40 m long at z = 1.0 m
            # gives u from -149228 to +150508 on a 1280-wide frame. Four frame
            # widths is far looser than any real vehicle needs and still
            # excludes that by three orders of magnitude.
            us = [p[0] for p in pts]
            vs = [p[1] for p in pts]
            if (max(us) - min(us) > 4 * W0) or (max(vs) - min(vs) > 4 * H0):
                drop["absurd"] += 1
                continue
            if cutoff is not None and min(p[1] for p in pts) >= cutoff:
                # The whole cuboid sits inside the ignored band. This is not a
                # tidiness filter: measured on a dashcam frame, the recorder
                # burns a timestamp into the bottom strip and the detector reads
                # those blocky white glyphs as cars, inventing four of them at
                # 55-70 m while placing them at the image bottom, which is
                # self-contradictory. Real traffic projects to v 340-388 and the
                # invented cars to v 688-739, so the band separates them cleanly.
                # (Re-measured after model_box_to_bottom; the first numbers,
                # 321-368 and 677-728, came from cuboids drawn h/2 too high.)
                drop["bottom"] += 1
                continue
            shape = ck.cuboid(label_map[name], f["index"], pts)
            if detector is not None:
                verdict, score = region_verdict(CUBOID_CHECK_NAME.get(name, name),
                                                cuboid_box(pts, W0, H0),
                                                det_by_class, check, strict)
                if verdict == "drop":
                    drop["strict"] += 1
                    continue
                if score is not None:
                    shape["score"] = score
                    review += score == SCORE_REVIEW
            shapes.append(shape)
            totals[name] = totals.get(name, 0) + 1
            n += 1
        print("  frame %3d  %-28s %3d cuboids" % (ck.frame_number(f), f["name"][-28:], n),
              file=sys.stderr)
    print("dropped: %d under --conf, %d class with no BDD label, %d not projectable, "
          "%d wholly inside the ignored bottom band, %d projecting absurdly large"
          % (drop["conf"], drop["class"], drop["geom"], drop["bottom"],
             drop["absurd"]), file=sys.stderr)
    if detector is not None:
        print("  %d of %d cuboid(s) no %s box covers, scored %.1f for review%s"
              % (review, len(shapes), a.corroborate_model, SCORE_REVIEW,
                 ("; %d dropped as strict" % drop["strict"]) if drop["strict"] else ""),
              file=sys.stderr)
    return shapes, totals


def ordered_frames(frames):
    """Frames in frame-index order, as a new list.

    Its own function rather than a sorted() call inside the adapter, because
    it is the one precondition tracking has that no other task does, and
    buried in a loop it was not testable. Mutation testing found exactly
    that: deleting the sort broke nothing in the suite.

    Every other adapter treats frames independently, so order was free. A
    tracker carries state from one call to the next, so out-of-order frames
    produce confident nonsense rather than an error.
    """
    return sorted(frames, key=lambda f: f["index"])


def split_reappearances(shapes, gate_floor=90.0, frac=0.55):
    """Cut a track where the object reappears too far away to be itself.

    Returns a list of shape runs, one per surviving identity.

    THIS WAS LEARNED EXPENSIVELY IN THIS WORKSPACE and is not a precaution I
    invented. On the Day 5 MOT lab (2026-11-13, 5 people over 150 frames of
    MOT17-09) one track had a person vanish at x=1268 on frame 117 and
    "reappear" at x=458 on frame 134: an 810 px jump in 16 frames, which is a
    different person. It passed every check that had been written, because a
    per-frame jump audit cannot see a jump that happens INSIDE a gap. There
    are no per-frame steps across a gap to measure.

    The gate is CONSTANT, which is the other half of the same lesson. The
    first version grew the gate with the miss count, reached roughly 784 px
    after a long absence, and cheerfully swallowed a stranger. A gate that
    relaxes the longer an object has been missing is a gate that is loosest
    exactly when the evidence is weakest.

    So: under-bridge rather than over-bridge. Two short true tracks cost an
    annotator a merge; one track holding two people costs them finding it
    first, and CVAT interpolates smoothly across the lie in the meantime.
    """
    if len(shapes) < 2:
        return [shapes]
    runs, run = [], [shapes[0]]
    for prev, cur in zip(shapes, shapes[1:]):
        if cur["frame"] - prev["frame"] > 1:
            px1, py1, px2, py2 = prev["points"]
            cx1, cy1, cx2, cy2 = cur["points"]
            jump = math.hypot((cx1 + cx2) / 2.0 - (px1 + px2) / 2.0,
                              (cy1 + cy2) / 2.0 - (py1 + py2) / 2.0)
            if jump > max(gate_floor, frac * abs(py2 - py1)):
                runs.append(run)
                run = [cur]
                continue
        run.append(cur)
    runs.append(run)
    return runs


# The COCO skeleton: which joints are joined by a limb. Written 0-based
# against COCO17 above; COCO publishes it 1-based, so every index here is one
# less than the number in that table.
COCO17_EDGES = [
    (15, 13), (13, 11),          # left ankle - knee - hip
    (16, 14), (14, 12),          # right ankle - knee - hip
    (11, 12),                    # hip to hip
    (5, 11), (6, 12),            # shoulder down to hip, each side
    (5, 6),                      # shoulder to shoulder
    (5, 7), (7, 9),              # left shoulder - elbow - wrist
    (6, 8), (8, 10),             # right shoulder - elbow - wrist
    (1, 2), (0, 1), (0, 2),      # eyes and nose
    (1, 3), (2, 4),              # eye to ear
    (3, 5), (4, 6),              # ear to shoulder
]

# Where each joint sits in the little figure CVAT draws in its label editor.
# A template space of roughly 0..100, nothing to do with image pixels.
# Laid out as a person FACING the viewer, so the subject's left is drawn on
# the viewer's right, which is why left_* carries the larger x.
COCO17_TEMPLATE = [
    (50, 10),                    # nose
    (54, 7), (46, 7),            # left eye, right eye
    (59, 9), (41, 9),            # left ear, right ear
    (63, 22), (37, 22),          # left shoulder, right shoulder
    (69, 38), (31, 38),          # left elbow, right elbow
    (73, 53), (27, 53),          # left wrist, right wrist
    (57, 52), (43, 52),          # left hip, right hip
    (59, 72), (41, 72),          # left knee, right knee
    (60, 92), (40, 92),          # left ankle, right ankle
]


# The course's HumanPose-17 guideline (section 1, and checked again in its
# review criteria) decides left and right BY THE PICTURE: "R points (even 2-16)
# lie on the right of the image, L points (odd 3-17) on the left, whether the
# driver faces the camera, turns away, twists, or the image is rotated 90
# degrees. Do not reason from the anatomical arm or leg." The pose model answers
# anatomically, and the numbered sublabels take COCO's order, so left_eye lands
# on "2" (an R point). For a driver facing the camera that is the same thing;
# for a driver seen from the side it is not, and course job 1655 held 39 of 160
# joint pairs with R left of L (measured 2026-11-18). Ordering each pair by x
# makes the rule hold for every pose. A pair at the same x is left alone.
COCO17_PAIRS = [(j, j + 1) for j in range(1, len(COCO17), 2)]


def image_sides(points, seen):
    """Each COCO left/right pair reordered so the left_* joint (an R point in
    the course's numbering) has the larger x. Pure; returns new lists, and a
    joint's seen flag travels with its coordinates."""
    pts, ok = list(points), list(seen)
    for l, r in COCO17_PAIRS:
        if pts[l][0] < pts[r][0]:
            pts[l], pts[r] = pts[r], pts[l]
            ok[l], ok[r] = ok[r], ok[l]
    return pts, ok


def crowded_note(frames, show=10):
    """One line for the frames that got more than one skeleton. Pure.

    The course's HumanPose-17 guideline wants one skeleton a picture, the
    driver's, and counts another as an error. None is removed here, because
    nothing in a pose model's output says which figure is the driver;
    framecheck.MANY_BODIES has what was measured. The run says where they are.
    """
    return ("  %d frame(s) got more than one skeleton: %s. The course's pose guideline "
            "wants one a picture, the driver's. Nothing was removed, so delete the others "
            "in CVAT; --report lists these frames as suspect"
            % (len(frames), frame_list(frames, show)))


def adapter_skeleton(frames, label_map, a):
    """Human pose as a CVAT SKELETON: joints joined by limbs.

    WHY THIS IS A SEPARATE TASK AND NOT A FLAG ON pose. `pose` emits all 17
    joints of a person as ONE points shape. CVAT receives 34 numbers with
    nothing saying which pair is an elbow, so it draws a cloud of dots and an
    annotator cannot grab a single wrist. A skeleton gives every joint its own
    sub-shape bound to its own sublabel, and the LABEL carries the edge list,
    which is what lets CVAT draw the limbs. The shape type is different, so
    the registry entry is different.

    A JOINT THE MODEL COULD NOT SEE IS MARKED outside, NEVER DROPPED. The
    elements are positional: drop the left ear and every joint after it
    silently becomes a different joint. Marking it absent keeps the mapping
    and tells the annotator the truth.
    """
    from ultralytics import YOLO
    model = YOLO(resolve_weights(a.model, a.trust_weights))
    parent = a.skeleton_label
    if parent not in label_map:
        raise SystemExit(
            "this job has no label called %r to hang a skeleton on. Labels "
            "here: %s. Pass --skeleton-label to choose one."
            % (parent, ", ".join(sorted(label_map))))
    # Offline runs have no server and therefore no sublabel ids. Placeholders
    # keep --dry-run honest about geometry while being obviously not real;
    # the push paths look the ids up and re-key before anything is sent.
    joint_ids = getattr(a, "joint_ids", None) or placeholder_joint_ids()

    shapes, totals, dropped, absent = [], {}, 0, 0
    crowded = []
    for f in frames:
        img = np.array(f["load"]())[:, :, ::-1]          # PIL RGB -> cv2 BGR
        # At the model's own input size, like pose: the note in adapter_pose
        # says what a larger one does to a close-up person.
        res = model.predict(img, conf=a.conf, verbose=False)[0]
        n = 0
        kp = res.keypoints
        if kp is not None and kp.xy is not None:
            confs = kp.conf
            for i, person in enumerate(kp.xy):
                # Which joints count as seen is joints_seen's rule, shared
                # with pose; its docstring holds the measurement.
                visible = joints_seen(person, confs[i] if confs is not None else None,
                                      a.kp_conf)
                xy = [(float(person[j][0]), float(person[j][1]))
                      for j in range(len(COCO17))]
                if getattr(a, "sides", "image") == "image":
                    xy, visible = image_sides(xy, visible)
                elements, seen = [], 0
                for j, name in enumerate(COCO17):
                    x, y = xy[j]
                    missing = not visible[j]
                    # A point the model placed outside the picture is absent
                    # whatever its confidence says. The course guideline lists
                    # a v=2 point outside the frame as a flag error and also
                    # forbids dragging it to the edge, so the coordinates stay
                    # and only the flag changes.
                    off = not (0 <= x < f["width"] and 0 <= y < f["height"])
                    hide = a.hidden == "occluded" and not off
                    elements.append(ck.skeleton_element(
                        joint_ids[name], f["index"], x, y,
                        outside=(off or (missing and not hide)),
                        occluded=(missing and hide)))
                    # Counted on confidence alone, which is what --min-joints
                    # was measured against (B18). Geometry decides the flags,
                    # not whether the figure is worth keeping.
                    seen += 0 if missing else 1
                if seen < a.min_joints:
                    dropped += 1
                    note(a, f, "info", "a figure with only %d visible joint(s) was "
                                       "left out (--min-joints %d)" % (seen, a.min_joints))
                    continue
                # Counted AFTER the drop, so the numerator and the
                # denominator describe the same set of figures. Counting it
                # before made two kept skeletons holding 23 visible joints
                # report as 24% visible, because a discarded figure's 17
                # absent joints were being divided by the kept ones.
                absent += len(COCO17) - seen
                shapes.append(ck.skeleton(label_map[parent], f["index"],
                                          elements))
                totals[parent] = totals.get(parent, 0) + 1
                n += 1
        if n == 0:
            note(a, f, "info", "the pose model found nobody here")
        if n > 1:
            crowded.append(ck.frame_number(f))
        print("  frame %3d  %-28s %3d skeleton(s)"
              % (ck.frame_number(f), f["name"][-28:], n), file=sys.stderr)
    if dropped:
        print("  %d figure(s) had fewer than %d visible joints and were dropped"
              % (dropped, a.min_joints), file=sys.stderr)
    if crowded:
        print(crowded_note(crowded), file=sys.stderr)
    if shapes:
        print("  %d joint(s) of %d marked %s, so %.0f%% were visible"
              % (absent, len(shapes) * len(COCO17), a.hidden,
                 100.0 * (1 - absent / float(len(shapes) * len(COCO17)))),
              file=sys.stderr)
    return shapes, totals


# The course's week-2 face job (task 480) does not want one 478-point cloud.
# It carries SEVEN region skeletons whose points are numbered 0-49 in a single
# sequence: 5 per eyebrow, 4 down the nose bridge, 8 per eye, 12 around the
# outer lip and 8 around the inner lip.
#
# This table says which mediapipe landmark each numbered point is, and it was
# MEASURED rather than read off a diagram. For each of the 50 points the index
# with the smallest mean distance to the job's own ten imported reference
# shapes wins; 7 of those 10 frames yield a face at --face-conf 0.3, so the
# mean is over 7 faces. The winning index sits 6.9 px from the reference point
# on average and 12.6 px away at worst, on faces 56-159 px wide, which makes
# this a starting point for an annotator rather than a finished answer.
#
# Two caveats worth knowing before trusting a point. The runner-up index is
# usually within 1 px of the winner, because the mesh is dense enough that
# several vertices sit on the same feature; and the nose bridge is the weakest
# of the seven, where a per-frame nearest-vertex vote picked mediapipe's
# canonical bridge line (168, 197, 195, 4) while the mean picked two side
# vertices, the two being separated by less than 0.3 px of mean error.
#
# --point-map FILE replaces the whole table for a job that numbers its points
# some other way.
FACE50 = {
    "longmaytrai": {"0": 70, "1": 63, "2": 66, "3": 107, "4": 55},
    "longmayphai": {"5": 336, "6": 296, "7": 282, "8": 283, "9": 276},
    "songmui": {"10": 168, "11": 351, "12": 248, "13": 4},
    "mattrai": {"14": 33, "15": 160, "16": 159, "17": 157, "18": 173,
                "19": 154, "20": 145, "21": 163},
    "matphai": {"22": 362, "23": 384, "24": 386, "25": 388, "26": 263,
                "27": 390, "28": 374, "29": 380},
    # 36, 42 and 46 are the mouth corners in the guideline (30/36 outer,
    # 42/46 inner), so they sit on mediapipe's corner landmarks 291, 78 and
    # 308. The nearest-mean vote had picked 375, 77 and 307, which put 36 on
    # the lower lip and pushed inner corner 46 outside the outer lip. Measured
    # on job 2007, 2026-11-19: normal-pass faces breaking a guideline rule
    # 12/19 -> 5/19; mean error on the 6 reference faces 0.0357 -> 0.0360 of a
    # face, i.e. no measurable cost.
    "moingoai": {"30": 61, "31": 74, "32": 37, "33": 0, "34": 267, "35": 272,
                 "36": 291, "37": 321, "38": 314, "39": 17, "40": 84,
                 "41": 91},
    "moitrong": {"42": 78, "43": 178, "44": 13, "45": 402, "46": 308,
                 "47": 403, "48": 15, "49": 179},
}


def load_point_map(path):
    """A {label: {point name: landmark index}} table from a JSON file.

    Checked here rather than at the first KeyError in the middle of a run:
    the file is a hand-written mapping and a typo in it would otherwise put
    an eyebrow point on a chin and say nothing.
    """
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    table = raw.get("mapping", raw)
    if not isinstance(table, dict) or not table:
        raise SystemExit("%s holds no mapping" % path)
    out = {}
    for lab, pts in table.items():
        if not isinstance(pts, dict) or not pts:
            raise SystemExit("%s: label %r has no points" % (path, lab))
        clean = {}
        for name, idx in pts.items():
            if not str(name).strip().isdigit():
                raise SystemExit("%s: label %r has a point called %r, and the "
                                 "point names must be the numbers the job uses"
                                 % (path, lab, name))
            if not isinstance(idx, int) or idx < 0:
                raise SystemExit("%s: label %r point %r maps to %r, which is "
                                 "not a landmark index" % (path, lab, name, idx))
            clean[str(name)] = idx
        out[str(lab)] = clean
    return out


def head_box(points, margin, width, height, floor=64.0):
    """A square crop around a head, from whichever COCO head joints were seen.

    Pure, which is the point: the clipping and the squaring are where a crop
    goes wrong, and both are testable without a model. `points` are the nose,
    eyes and ears the pose model placed, so their spread is roughly the width
    of the face; `margin` turns that into a box with room for the chin and the
    hair. The box is clipped to the frame and can therefore come back smaller
    than `margin` asked for, or non-square at an edge.
    """
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    side = max(max(xs) - min(xs), max(ys) - min(ys)) * float(margin)
    half = max(side, float(floor)) / 2.0
    return (max(0.0, cx - half), max(0.0, cy - half),
            min(float(width), cx + half), min(float(height), cy + half))


def eye_roll(left_eye, right_eye):
    """Tilt of the eye line in degrees, in [-90, 90]. Pure.

    Which eye is which does not matter, so the answer is folded into a half
    turn: a line is as tilted as its reflection. 0 is level, +-90 is a face
    lying on its side, which is what the reclining-driver frames are.
    """
    dx = float(right_eye[0]) - float(left_eye[0])
    dy = float(right_eye[1]) - float(left_eye[1])
    if dx == 0.0 and dy == 0.0:
        return 0.0
    ang = math.degrees(math.atan2(dy, dx))
    while ang > 90.0:
        ang -= 180.0
    while ang < -90.0:
        ang += 180.0
    return ang


def _head_boxes(img, model, a):
    """(box, roll) for every head a pose model finds in one frame."""
    res = model.predict(np.array(img)[:, :, ::-1], conf=a.conf, verbose=False)[0]
    kp = res.keypoints
    if kp is None or kp.xy is None:
        return []
    W, H = img.size
    confs = kp.conf
    out = []
    for i, person in enumerate(kp.xy):
        seen, eyes = [], {}
        for j in range(5):                       # nose, both eyes, both ears
            c = 1.0 if confs is None else float(confs[i][j])
            x, y = float(person[j][0]), float(person[j][1])
            if c >= a.kp_conf and 0 <= x < W and 0 <= y < H:
                seen.append((x, y))
                if j in (1, 2):
                    eyes[j] = (x, y)
        if seen:
            roll = eye_roll(eyes[1], eyes[2]) if len(eyes) == 2 else 0.0
            out.append((head_box(seen, a.head_margin, W, H), roll))
    return out


def _faces_in_crop(mp, det, img, box, roll=0.0, min_side=256.0, min_roll=15.0):
    """Landmarks of any face inside one crop, in FULL-FRAME coordinates.

    Three things happen here, in the order that matters.

    The crop is enlarged until its short side reaches min_side, because a face
    this detector missed is usually a small patch of a big frame.

    A tilted crop is turned upright first. mediapipe's face detector expects
    an upright face, and the frames it misses on this job are the reclining
    ones. The rotation is done with cv2 so the way back is
    invertAffineTransform rather than trigonometry written twice; the sign
    convention is settled by TRYING it, since a wrong sign doubles the tilt
    and finds nothing, which is exactly the signal to flip it.

    Coordinates come back in the full frame either way: mediapipe normalises
    to the image it was handed, so the crop's own size undoes the enlargement.
    """
    from PIL import Image
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    crop = img.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    scale = min(8.0, max(1.0, min_side / float(min(cw, ch))))
    if scale > 1.0:
        crop = crop.resize((int(cw * scale), int(ch * scale)), Image.LANCZOS)
    arr = np.array(crop)
    rw, rh = crop.size

    def detect(image_arr):
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=image_arr))
        return getattr(res, "face_landmarks", None) or []

    groups = detect(arr)
    if groups:
        return [[(x0 + lm.x * cw, y0 + lm.y * ch) for lm in g] for g in groups]
    if abs(roll) < min_roll:
        return []
    for angle in (roll, -roll):
        M = cv2.getRotationMatrix2D((rw / 2.0, rh / 2.0), angle, 1.0)
        turned = cv2.warpAffine(arr, M, (rw, rh), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        groups = detect(turned)
        if not groups:
            continue
        inv = cv2.invertAffineTransform(M)
        out = []
        for g in groups:
            pts = []
            for lm in g:
                xr, yr = lm.x * rw, lm.y * rh
                xc = inv[0, 0] * xr + inv[0, 1] * yr + inv[0, 2]
                yc = inv[1, 0] * xr + inv[1, 1] * yr + inv[1, 2]
                pts.append((x0 + xc / scale, y0 + yc / scale))
            out.append(pts)
        return out
    return []


def face_check(pts, table, width, height):
    """framecheck's verdict on ONE face mediapipe returned, before it becomes
    shapes: the same guideline rules --report applies to a finished job.

    `pts` are the landmarks in frame pixels, `table` the {region: {point:
    landmark}} map. A table whose regions are not the course's seven gives
    no verdict (framecheck only knows those), so the gate is then a no-op.
    """
    regions, sub = {}, {}
    for lab, mapping in table.items():
        els = []
        for p, idx in mapping.items():
            if idx >= len(pts):
                continue
            x, y = pts[idx]
            sub[(lab, p)] = (lab, str(p))
            els.append({"label_id": (lab, p), "points": [x, y],
                        "outside": not (0 <= x < width and 0 <= y < height)})
        regions[lab] = [{"elements": els}]
    return framecheck.face_problems(regions, sub)


def face_rejection(pts, table, width, height):
    """The first SHAPE rule a candidate face breaks, or None.

    Only framecheck.SHAPE_RULES reject: brows below eyes, eyes on the wrong
    sides, a nose running up, an eye outline crossing itself. The two mouth
    rules do not, because on job 2007 they fired on head-crop faces that sat
    within 0.02-0.12 of a face of the reference; a point outside the picture
    does not either, the guideline marks those.
    """
    for level, text in face_check(pts, table, width, height):
        if level == "suspect" and any(k in text for k in framecheck.SHAPE_RULES):
            return text
    return None


def face_apart(p1, p2, table):
    """Mean distance between two candidate faces over the table's points, as a
    share of their mean size. Under 0.10 they are the same face found twice."""
    idx = sorted({i for m in table.values() for i in m.values()
                  if i < len(p1) and i < len(p2)})
    if not idx:
        return float("inf")

    def size(p):
        xs, ys = [p[i][0] for i in idx], [p[i][1] for i in idx]
        return max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    s = (size(p1) + size(p2)) / 2.0
    return sum(math.dist(p1[i], p2[i]) for i in idx) / len(idx) / s


def refit_face(pts, alternates, table, width, height, same=0.10):
    """A better fit of the SAME face, or the face as it was.

    `alternates` are (name, callable) pairs; each callable returns landmarks or
    None and is only called while no better fit has been found, because each
    one runs the model again. An alternate is taken only if it lands within
    `same` of the face (so it is that face, not a passenger), breaks no shape
    rule, and breaks fewer guideline rules. Measured on job 2010, 2026-11-19:
    frames 99 and 102 were found by every setting at once (29 of 29 agreeing)
    and only the default pass broke a rule; the 2x copy and the head crops
    were clean. Returns (landmarks, name of the alternate used or None).
    """
    def rules(p):
        return sum(1 for lv, _ in face_check(p, table, width, height) if lv == "suspect")
    base = rules(pts)
    if base == 0:
        return pts, None
    for name, make in alternates:
        alt = make()
        if not alt or face_apart(pts, alt, table) >= same:
            continue
        if face_rejection(alt, table, width, height) is None and rules(alt) < base:
            return alt, name
    return pts, None


def crop_turns(spec):
    """--crop-turns "20,40" -> [20.0, 40.0]; "" -> []. Each is tried both ways."""
    return [abs(float(t)) for t in str(spec or "").split(",") if t.strip()]


def driver_face(faces):
    """The one face to keep when a frame shows several.

    The Face Landmark-50 guideline (section 4): "more than one face: choose
    the driver's". Course job 2007 frame 0 got two faces seven skeletons each
    (measured 2026-11-18, nose tops at x 394 and 558). The cabin camera faces
    the driver, so the driver's face is the nearest and therefore the largest;
    the size used is the area of the box around the face's landmarks. Pure.
    """
    def area(pts):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))
    return max(faces, key=area) if faces else None


def adapter_face_skeleton(frames, label_map, a):
    """Facial landmarks as SEVERAL CVAT skeletons, one per face region.

    WHY THIS IS NOT A FLAG ON face. `face` emits one points shape carrying all
    478 landmarks. On a job whose labels are seven region skeletons that is the
    wrong shape twice over: CVAT draws a cloud whose points belong to no
    sublabel, and the export carries none of the point numbers the rubric
    scores. Here each region becomes its own skeleton, its elements in the
    job's own point order, so the export names every point.

    WHICH LANDMARK IS WHICH comes from FACE50 or --point-map, measured against
    the job's reference shapes; FACE50's comment holds the numbers and their
    limits.

    A point whose landmark lands outside the picture is marked outside, the
    rule adapter_skeleton follows. Nothing else is flagged: mediapipe reports
    no per-point visibility, so the far half of a profile face is placed with
    the same confidence as the near half. That is the first thing to check
    when reviewing one of these.
    """
    from PIL import Image
    table = a.point_table
    absent = [lab for lab in table if lab not in label_map]
    if absent:
        raise SystemExit(
            "this job has no label(s) called %s. Labels here: %s. Pass "
            "--point-map with a table for this job."
            % (", ".join(repr(m) for m in sorted(absent)),
               ", ".join(sorted(label_map))))
    # Offline runs have no server and so no sublabel ids. Placeholders keep a
    # dry run honest about geometry while being obviously not real; main()
    # looks the ids up for any run against a job.
    ids = getattr(a, "face_ids", None) or placeholder_face_ids(table)
    mp, det = _mp_landmarker("face", a.max_subjects, a.face_conf)
    head_model = None
    if a.head_crop:
        from ultralytics import YOLO
        head_model = YOLO(resolve_weights(a.head_model, a.trust_weights))
    shapes, totals = [], {}
    faces = blank = rescued = extra = rejected = refits = 0
    extra_frames = []
    rescued_frames = []
    for f in frames:
        img = f["load"]()
        W, H = f["width"], f["height"]
        use = (img if a.face_upscale == 1 else
               img.resize((W * a.face_upscale, H * a.face_upscale),
                          Image.LANCZOS))
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=np.array(use)))
        groups = getattr(res, "face_landmarks", None) or []
        faces_here = [[(lm.x * W, lm.y * H) for lm in g] for g in groups]
        # SECOND PASS, and only where the first found nothing. A face this
        # model misses is usually small or turned rather than absent, and it
        # fills a head crop even when it is a scrap of the whole frame. The
        # pose model is used only to say WHERE a head is; nothing it outputs
        # reaches the shapes.
        from_crop = False
        if not faces_here and head_model is not None:
            for box, roll in _head_boxes(img, head_model, a):
                found = []
                # The pose model's own tilt first, then fixed turns. Measured
                # on job 2010: frame 94's head is tilted 11 degrees, under the
                # 15-degree trigger, so the crop was never turned and no face
                # was found; turned 20 or 40 degrees, 15 of 30 settings found
                # the same rule-clean face.
                for turn in [roll] + crop_turns(getattr(a, "crop_turns", "20,40")):
                    got = _faces_in_crop(mp, det, img, box, turn,
                                         min_roll=15.0 if turn == roll else 0.0)
                    if got and getattr(a, "rescue_check", True):
                        # The gate. Measured on job 1819, 3 of 7 head-crop
                        # faces were over half a face off; a face that breaks
                        # a shape rule is dropped rather than pushed, and the
                        # frame stays on the report's list for a person.
                        why = face_rejection(got[0], table, W, H)
                        if why:
                            rejected += 1
                            note(a, f, "info", "a head-crop face was rejected: %s" % why)
                            got = []
                    if got:
                        found = got
                        break
                if found:
                    faces_here.append(found[0])
                    rescued += 1
                    from_crop = True
                    origin(a, f, "head crop")
                if len(faces_here) >= a.max_subjects:
                    break
            if faces_here:
                rescued_frames.append(ck.frame_number(f))
                note(a, f, "suspect", "face came from the head-crop pass; on job "
                                      "1819, 3 of 7 such faces were badly wrong")
        if not faces_here:
            blank += 1
            note(a, f, "info", "the face model found no face here%s"
                 % ("" if a.head_crop else "; --head-crop may find one"))
        if len(faces_here) > 1:
            extra += len(faces_here) - 1
            extra_frames.append(ck.frame_number(f))
            note(a, f, "info", "%d other face(s) left out: only the driver's "
                               "(largest) is labelled" % (len(faces_here) - 1))
            faces_here = [driver_face(faces_here)]
        if faces_here and not from_crop and getattr(a, "refit", True):
            def twice(img=img, W=W, H=H):
                big = img.resize((W * 2, H * 2), Image.LANCZOS)
                r2 = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=np.array(big)))
                g2 = getattr(r2, "face_landmarks", None) or []
                return driver_face([[(lm.x * W, lm.y * H) for lm in g] for g in g2])

            def crops(img=img):
                for box, roll in (_head_boxes(img, head_model, a)
                                  if head_model is not None else []):
                    got = _faces_in_crop(mp, det, img, box, roll)
                    if got:
                        return got[0]
                return None
            new, how = refit_face(faces_here[0], [("a 2x copy", twice),
                                                  ("a head crop", crops)], table, W, H)
            if how:
                faces_here[0] = new
                refits += 1
                origin(a, f, "refit from %s" % how)
                note(a, f, "info", "face refitted from %s: the first fit broke a "
                                   "guideline rule, this one is the same face and "
                                   "breaks fewer" % how)
        for pts in faces_here:
            faces += 1
            for lab in sorted(table):
                elements = []
                for p in sorted(table[lab], key=int):
                    idx = table[lab][p]
                    if idx >= len(pts):
                        raise SystemExit(
                            "the map wants landmark %d for %s point %s, but "
                            "this model returns only %d landmarks"
                            % (idx, lab, p, len(pts)))
                    x, y = pts[idx]
                    off = not (0 <= x < W and 0 <= y < H)
                    elements.append(ck.skeleton_element(
                        ids[lab][p], f["index"], x, y, outside=off))
                shapes.append(ck.skeleton(label_map[lab], f["index"], elements))
                totals[lab] = totals.get(lab, 0) + 1
        print("  frame %3d  %-28s %3d face(s)%s"
              % (ck.frame_number(f), f["name"][-28:], len(faces_here),
                 "  (from a head crop)"
                 if ck.frame_number(f) in rescued_frames else ""), file=sys.stderr)
    if blank:
        print("  %d frame(s) held no face at --face-conf %.2f, and nothing "
              "was emitted for them" % (blank, a.face_conf), file=sys.stderr)
    if extra:
        print("  %d more face(s) on frame(s) %s were left out: the guideline wants "
              "only the driver's, taken as the largest face"
              % (extra, extra_frames), file=sys.stderr)
    if rejected:
        print("  %d head-crop face(s) broke a guideline rule and were dropped "
              "(--no-rescue-check keeps them)" % rejected, file=sys.stderr)
    if refits:
        print("  %d face(s) refitted: a 2x copy or head crop gave the same face "
              "with fewer guideline rules broken (--no-refit keeps the first fit)"
              % refits, file=sys.stderr)
    if rescued:
        print("  %d face(s) on %d frame(s) came from the head-crop pass and "
              "are the ones to review first: %s"
              % (rescued, len(rescued_frames), rescued_frames),
              file=sys.stderr)
    if faces:
        print("  %d face(s) became %d skeleton(s) across %d label(s), %d "
              "point(s) each" % (faces, len(shapes), len(table),
                                 sum(len(v) for v in table.values())),
              file=sys.stderr)
    return shapes, totals


def adapter_tracking(frames, label_map, a):
    """Follow the same object across frames and emit CVAT tracks, not shapes.

    WHAT MAKES THIS DIFFERENT FROM adapter_bbox IS IDENTITY, not detection.
    bbox answers "what is in this frame". This answers "which of these is the
    same car as last frame", and that second answer is the whole content of a
    CVAT track. The detections may be identical; the payload is not.

    ByteTrack through ultralytics rather than an associator written here. The
    part that makes tracking survive a missed detection is the motion model,
    and a Kalman filter rewritten in this file would be strictly worse than
    the one already installed with a dependency the tool already has.
    --tracker botsort.yaml swaps in appearance re-identification, which holds
    an identity better through an occlusion and costs speed.

    TWO DECISIONS WORTH KNOWING ABOUT.

    Frames are sorted by index before anything runs. Every other adapter
    treats frames independently, so order was free; here a shuffled sequence
    silently produces nonsense, because the tracker's state is carried from
    one call to the next.

    A gap is interpolated, but only when the object reappears somewhere it
    plausibly could have gone. See split_reappearances below for why that
    qualification is not optional.
    """
    from ultralytics import YOLO
    model = YOLO(resolve_weights(a.model, a.trust_weights))
    names = model.names
    ordered = ordered_frames(frames)
    n_frames = len(ordered)
    seen, no_id, lost = {}, 0, {}
    for f in ordered:
        img = np.array(f["load"]())[:, :, ::-1]          # PIL RGB -> cv2 BGR
        res = model.track(img, conf=a.conf, persist=True, tracker=a.tracker,
                          verbose=False)[0]
        n = 0
        for b in (res.boxes or []):
            if b.id is None:
                # The detector saw something the tracker would not commit an
                # identity to. A shape with no id cannot join a track, and
                # inventing one would fabricate the very thing being measured.
                no_id += 1
                continue
            name = job_label_name(fix(names[int(b.cls)]), label_map)
            if a.wanted and name not in a.wanted:
                continue
            if name not in label_map:
                lost[name] = lost.get(name, 0) + 1
                continue
            tid = int(b.id)
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            rec = seen.setdefault(tid, {"label": name, "shapes": []})
            rec["shapes"].append(ck.tracked_shape(
                f["index"], "rectangle", [x1, y1, x2, y2]))
            n += 1
        print("  frame %3d  %-28s %3d tracked"
              % (ck.frame_number(f), f["name"][-28:], n), file=sys.stderr)

    if lost:
        print(dropped_note(lost), file=sys.stderr)
    if no_id:
        print("  %d detection(s) carried no track id and were dropped" % no_id,
              file=sys.stderr)

    tracks, totals, spans, gappy, split = [], {}, [], 0, 0
    for tid in sorted(seen):
        rec = seen[tid]
        runs = split_reappearances(rec["shapes"], a.track_gate)
        split += len(runs) - 1
        for shapes in runs:
            span = shapes[-1]["frame"] - shapes[0]["frame"] + 1
            if span > len(shapes):
                gappy += 1
            if span < a.min_track_frames:
                # A one or two frame identity is usually a false positive the
                # tracker never confirmed, and it costs an annotator more to
                # delete than it saves.
                continue
            tracks.append(ck.track(label_map[rec["label"]],
                                   ck.close_track(shapes, n_frames)))
            totals[rec["label"]] = totals.get(rec["label"], 0) + 1
            spans.append(span)

    if split:
        print("  %d track(s) cut where the object reappeared further than the "
              "gate allows; see split_reappearances" % split, file=sys.stderr)

    if spans:
        print("  %d track(s) kept, spans %d-%d frames, median %d; %d had gaps"
              % (len(tracks), min(spans), max(spans),
                 sorted(spans)[len(spans) // 2], gappy), file=sys.stderr)
    dropped = len(seen) - len(tracks)
    if dropped:
        print("  %d identity/identities seen on fewer than %d frames were "
              "dropped" % (dropped, a.min_track_frames), file=sys.stderr)
    return tracks, totals


# The course's 3D guideline's eight labels, in its order. Offline they stand in
# for a job's labels, as the 2D class lists do for the 2D tasks.
LIDAR_LABELS = ("Car", "Truck", "Trailer", "Bus", "Construction_vehicle", "Pedestrian",
                "Two_wheels", "Barrier")
# Tasks that read point clouds and write 3D geometry. run_problems needs to
# know without the registry; a test holds this to the registry's "dimension".
POINT_CLOUD_TASKS = ("lidar3d",)
# A Car track at least this long may be a pickup, which the guideline counts as
# a Truck: its size table gives pickups 5.2-6.2 m, SUVs and vans 4.4-5.3 m. The
# detector calls most pickups car (seen on job 2801), so the run counts them.
PICKUP_LENGTH = 5.2


def job_label(name, label_map):
    """The id of the job's label called `name`, matched regardless of case and
    of a space where the job has an underscore, or None. Pure."""
    if name in label_map:
        return label_map[name]
    key = str(name).lower().replace(" ", "_")
    for k, v in label_map.items():
        if str(k).lower().replace(" ", "_") == key:
            return v
    return None


def lidar_min_score(text):
    """track3d.MIN_SCORE with --lidar-min-score's changes made. Pure.

    "vehicle=0.6,two_wheels=0.5" sets two groups and keeps the rest; "off"
    leaves a group out. Anything else raises ValueError naming the part.
    """
    out = dict(track3d.MIN_SCORE)
    for part in [p.strip() for p in str(text or "").split(",") if p.strip()]:
        group, sep, value = part.partition("=")
        group, value = group.strip(), value.strip().lower()
        if not sep or group not in out:
            raise ValueError("%r is not GROUP=SCORE with GROUP one of %s"
                             % (part, ", ".join(sorted(out))))
        if value == "off":
            out[group] = None
            continue
        try:
            score = float(value)
        except ValueError:
            raise ValueError("%r: the score must be a number from 0 to 1, or off" % part)
        if not 0.0 <= score <= 1.0:
            raise ValueError("%r: the score must be a number from 0 to 1, or off" % part)
        out[group] = score
    return out


def bevfusion_problems(a):
    """Why --lidar-bevfusion cannot run with the other lidar3d flags given, as
    a list (empty when it can). Pure.

    The flag turns on one measured combination: BEVFusion fused with the second
    model, its own floors and its own linking. Flags that would change one part
    of it are refused rather than ignored."""
    if not getattr(a, "lidar_bevfusion", False):
        return []
    out = []
    if not getattr(a, "lidar_judge", True):
        out.append("--lidar-bevfusion fuses each sweep's boxes with the second LiDAR model's "
                   "(PointPillars), which --no-lidar-judge switches off")
    if getattr(a, "lidar_min_score", None):
        out.append("--lidar-bevfusion brings its own score floors (vehicle 0.55, barrier 0.40, "
                   "pedestrian 0.45, two_wheels 0.45), so --lidar-min-score cannot change them")
    if getattr(a, "lidar_min_boxes", track3d.MIN_BOXES) != track3d.MIN_BOXES:
        out.append("--lidar-bevfusion was measured with the default --lidar-min-boxes (%d), "
                   "so it cannot be changed" % track3d.MIN_BOXES)
    return out


def _min_score_arg(text):
    try:
        return lidar_min_score(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def lidar_clouds(part):
    """Each frame's point cloud, checked against the point count CVAT lists
    for it, which catches files matched to the wrong frames before a model
    runs. Frames read offline list no count and are not checked."""
    clouds = []
    for f in part:
        try:
            blob = f["load"]()
            have = lidar3d.declared_points(blob)
        except (ValueError, KeyError, IndexError) as e:
            raise SystemExit("frame %s (%s): not a point cloud this tool can read: %s"
                             % (ck.frame_number(f), f.get("name"), e))
        listed = f.get("points")
        if listed is not None and int(listed) != have:
            raise SystemExit("frame %s (%s): the file holds %d points where CVAT lists "
                             "%s, so the files and the frames are out of step. Nothing "
                             "was written." % (ck.frame_number(f), f.get("name"), have,
                                               listed))
        clouds.append(lidar3d.read_pcd(blob))
    return clouds


def adapter_lidar3d(frames, label_map, a):
    """3D cuboid TRACKS for a point-cloud job, from each frame's LiDAR sweep.

    The frames are cut into the job's sequences by name (track3d.scenes).
    Within a sequence: lidar3d's CenterPoint finds boxes in every sweep,
    track3d works out how the recording car moved and links the boxes into
    tracks, and the tracks that pass track3d.left_out are written, one CVAT
    track per stretch within the guideline's range, a cuboid on every frame
    (gaps filled), size locked, closed with an outside shape where it ends.

    The score floors come with the weights that load (track3d.floors_for):
    chosen on nuScenes val for the fine-tuned default, measured on job 2801 for
    the published checkpoint. What it does not do: mark occlusion (a gap-filled box
    may be a missed detection as easily as a hidden object, so none is
    marked; the run counts them), pre-annotate Two_wheels, or tell a pickup
    from a car (the run counts the long cars).

    With --lidar-bevfusion (off by default) the detector is BEVFusion
    (bevfusion3d.py) in place of CenterPoint, and pipeline3d.py's steps run at
    fixed points of this order: each sweep's boxes fused with the second
    model's before linking, linking with lower start and continue scores, a
    track's size from its 3 best boxes with the corner nearest the sensor kept
    in place, the floors made for this detector, short low-scoring tracks left
    out, the second opinion asked on the detector's own frames only, a track
    that stands still written at one centre, the range applied once more, and
    each stretch written as the fewest keyframes CVAT interpolates it back
    from. Only that whole combination was measured, so none of it can be
    switched on alone.
    """
    import torch
    min_boxes = getattr(a, "lidar_min_boxes", track3d.MIN_BOXES)
    total = getattr(a, "total_frames", None) or (max(f["index"] for f in frames) + 1
                                                 if frames else 0)
    wanted = {w.lower() for w in a.wanted} if getattr(a, "wanted", None) else None
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bev = bool(getattr(a, "lidar_bevfusion", False))
    if bev:
        # Imported here only: bevfusion3d needs spconv, which the rest of the tool does not.
        import bevfusion3d
        import pipeline3d
        for problem in bevfusion_problems(a):
            raise SystemExit(problem + ". Nothing was written.")
        # load_model stops with one line when spconv is missing.
        model = bevfusion3d.load_model(beside_script(os.path.join("models", bevfusion3d.WEIGHTS)),
                                       dev)
        floors = dict(pipeline3d.FLOORS)
    else:
        path, note = lidar3d.choose_weights(beside_script(a.model))
        if note:
            print(note, file=sys.stderr)
        model = lidar3d.load_model(path, dev)
        # The floors made for the weights that loaded, unless --lidar-min-score set them.
        floors = (getattr(a, "lidar_min_score", None)
                  or track3d.floors_for(getattr(model, "weights_sha256", None)))
    # The second opinion (track3d.CONFIRM says what was measured). Off with
    # --no-lidar-judge, which is the run as it was before 2026-11-25.
    judge = None
    if getattr(a, "lidar_judge", True):
        judge = pointpillars.load_model(beside_script(os.path.join("models", pointpillars.WEIGHTS)),
                                        dev)
    # Claude on the camera pictures (camreview says what was measured). Opt-in:
    # it spends money and sends one crop per track to Anthropic's API.
    reviewer, reviewed, relabelled, pictures = None, [], [], {}
    if getattr(a, "lidar_review", False):
        print("--lidar-review: one camera crop per track goes to Anthropic's API (%s), about "
              "$0.01 a track as measured on job 2801" % camreview.MODEL, file=sys.stderr)
        reviewer = camreview.Reviewer()
    tracks, totals, dropped = [], {}, {}
    linked_n = kept_n = split = past = filled = long_cars = 0
    fusion, keyframes_n, covered_n = {}, 0, 0
    missing = set()
    for key, part in track3d.scenes(frames):
        clouds = lidar_clouds(part)
        poses, fits = track3d.sequence_poses(clouds)
        if bev:
            found = [bevfusion3d.detect(model, c, dev, score_floor=lidar3d.SCORE_FLOOR)
                     for c in clouds]
        else:
            found = [lidar3d.detect(model, c, dev) for c in clouds]
        seconds = [pointpillars.detect(judge, c, dev) for c in clouds] if judge else None
        backing = None
        if bev:
            found, backing = pipeline3d.fuse_sequence(found, seconds, lidar3d.SCORE_FLOOR, fusion)
            linked = pipeline3d.link(found, poses)
        else:
            linked = track3d.link(found, poses)
        linked_n += len(linked)
        worst = min([share for share, _ in fits[1:]] or [1.0])
        print("sequence %s: %d frame(s); the recording car moved %.0f m; worst "
              "sweep-to-sweep alignment matched %.0f%% of the structure points; "
              "%d track(s) linked"
              % (key or "-", len(part), float(np.hypot(*poses[-1][:2, 2])),
                 100.0 * worst, len(linked)), file=sys.stderr)
        for t in linked:
            info = pipeline3d.describe(t, poses) if bev else track3d.describe(t, poses)
            reason = track3d.left_out(info, len(part), floors, min_boxes)
            if reason is None and bev and pipeline3d.short_low_score(info, floors):
                reason = pipeline3d.SHORT_REASON
            need = track3d.CONFIRM.get(info["group"])
            if reason is None and seconds is not None and need is not None:
                # With --lidar-bevfusion only the frames holding a BEVFusion box are asked,
                # so a box the second model found alone cannot confirm itself.
                asked = (pipeline3d.confirm_rows(info["boxes"], t["items"], backing) if bev
                         else info["boxes"])
                if track3d.second_opinion(asked, seconds, info["group"]) < need:
                    reason = "unconfirmed"
            label = track3d.LABELS.get(info["class"])
            if reason is None and wanted is not None and label.lower() not in wanted:
                reason = "classes"
            if reason:
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            if reviewer is not None:
                said = review_track(reviewer, info, part, pictures, label)
                reviewed.append(said)
                action, new = camreview.decide(said["verdict"], said["label"], label)
                if action != "keep":
                    print("  camera review, %s track from frame %s: %s (%s)"
                          % (label, ck.frame_number(part[info["first"]]),
                             "not written" if action == "drop" else "now " + new,
                             said["reason"][:90]), file=sys.stderr)
                if action == "drop":
                    dropped["review"] = dropped.get("review", 0) + 1
                    continue
                if action == "relabel":
                    relabelled.append((label, new))
                    label = new
            label_id = job_label(label, label_map)
            if label_id is None:
                missing.add(label)
                continue
            kept_n += 1
            limit = track3d.RANGE[info["group"]]
            runs = track3d.in_range_runs(info["boxes"], limit)
            if bev:
                # The standing-still rewrite moves boxes after the range cut, so the cut runs again.
                runs = pipeline3d.range_guard(
                    pipeline3d.static_runs(runs, info["boxes"], t["items"], poses), limit)
            split += max(len(runs) - 1, 0)
            past += len(info["boxes"]) - sum(len(r) for r in runs)
            for run in runs:
                shapes = [ck.tracked_shape(
                    part[k]["index"], "cuboid",
                    ck.cuboid_3d_points((x, y, z), (0.0, 0.0, yaw % (2.0 * math.pi)), size))
                    for k, x, y, z, size, yaw, _ in run]
                filled += sum(1 for b in run if b[6])
                if bev:
                    try:
                        closed = pipeline3d.close_sparse(shapes, total)
                    except ValueError as e:
                        raise SystemExit("--lidar-bevfusion: %s. Nothing was written." % e)
                    keyframes_n += sum(1 for s in closed if not s["outside"])
                    covered_n += len(run)
                else:
                    closed = ck.close_track(shapes, total)
                # Keep detector evidence separate from CVAT's shape schema.
                if getattr(a, "lidar_scores", None) is not None:
                    scores = {k: float(box["score"]) for k, box, _, _ in t["items"]}
                    a.lidar_scores.append({part[b[0]]["index"]: scores.get(b[0]) for b in run})
                tracks.append(ck.track(label_id, closed))
                totals[label] = totals.get(label, 0) + 1
                if label == "Car" and run[0][4][0] >= PICKUP_LENGTH:
                    long_cars += 1
    words = {"score": "best box under its group's score", "range": "never within range",
             "short": "vehicle with too few boxes mid-sequence",
             "off": "Two_wheels or another group switched off", "classes": "not in --classes",
             "unconfirmed": "not seen by the second model (PointPillars)",
             "review": "not real by the camera review",
             "short_low_score": "short and low-scoring (--lidar-bevfusion)"}
    print("kept %d of %d linked track(s), written as %d CVAT track(s)%s"
          % (kept_n, linked_n, len(tracks),
             "; left out: " + ", ".join("%d %s" % (n, words.get(r, r))
                                        for r, n in sorted(dropped.items()))
             if dropped else ""), file=sys.stderr)
    if bev:
        print("  --lidar-bevfusion: %d BEVFusion box(es) fused with a PointPillars box; the CVAT "
              "tracks are written as %d keyframe(s) for the %d cuboid(s) they cover, and CVAT "
              "interpolates the frames between keyframes"
              % (fusion.get("fused_pairs", 0), keyframes_n, covered_n), file=sys.stderr)
    if split:
        print("  %d track(s) were cut where the object left its range; the guideline "
              "starts a new track when it comes back" % split, file=sys.stderr)
    if past:
        print("  %d cuboid(s) of kept tracks lie past their class's range (vehicles "
              "50 m, people 40 m, barriers 30 m) and were left out" % past,
              file=sys.stderr)
    if filled:
        print("  %d cuboid(s) fill frames the detector missed. They are not marked "
              "occluded, because a miss is not always an occlusion: check them"
              % filled, file=sys.stderr)
    if long_cars:
        print("  %d Car track(s) are %.1f m or longer: a pickup is a Truck in the "
              "guideline's size table, check them" % (long_cars, PICKUP_LENGTH),
              file=sys.stderr)
    if missing:
        print("WARNING: this job has no label for %s, so those tracks were not written"
              % ", ".join(sorted(missing)), file=sys.stderr)
    if reviewer is not None:
        kinds = {}
        for said in reviewed:
            kinds[said["verdict"]] = kinds.get(said["verdict"], 0) + 1
        print("camera review: %d track(s) looked at (%s); %d relabelled%s; %d call(s), %d tokens "
              "in, %d out, $%.2f"
              % (len(reviewed), ", ".join("%d %s" % (n, k) for k, n in sorted(kinds.items())),
                 len(relabelled),
                 " (" + ", ".join("%s->%s" % p for p in relabelled) + ")" if relabelled else "",
                 reviewer.calls, reviewer.tokens_in, reviewer.tokens_out,
                 camreview.cost(reviewer.tokens_in, reviewer.tokens_out)), file=sys.stderr)
    return tracks, totals


def nonempty_refusal(a, held):
    """Why a 3D push must not go ahead into a job that already holds work, or
    None. Prints what the job holds either way, so a dry run shows it too.

    lidar3d only adds; it never removes what is there. On 2026-11-26 a push
    into job 2620 landed 87 tracks on top of 646 the job already held, and
    nothing said so until the read-back afterwards. Now a push into a job
    holding anything stops before the model runs (and before any paid review),
    unless --allow-nonempty-job says that is intended.
    """
    n = (len(held.get("tracks", [])), len(held.get("shapes", [])), len(held.get("tags", [])))
    print("job %d already holds %d track(s), %d shape(s), %d tag(s)" % ((a.job,) + n),
          file=sys.stderr)
    if not any(n) or not a.push or a.dry_run or getattr(a, "allow_nonempty_job", False):
        return None
    return ("refusing to push into job %d: it already holds %d track(s), %d shape(s) and %d "
            "tag(s), and this run only adds, so its tracks would sit on top of that work. "
            "Look at the job first; pass --allow-nonempty-job to push anyway."
            % ((a.job,) + n))


def review_track(reviewer, info, part, cache, label):
    """Claude's verdict on one track, from the camera that sees the detected box
    in the middle of the track. {verdict, label, reason}; verdict "unreviewed"
    when the frame has no pictures (offline, or a job without them) or no
    camera sees the box. cache keeps each frame's pictures for the run."""
    real = [b for b in info["boxes"] if not b[6]]
    k, x, y, z, size, yaw, _ = real[len(real) // 2]
    frame = part[k]
    if frame.get("pictures") is None:
        return {"verdict": "unreviewed", "label": "none", "reason": "no camera pictures"}
    if frame["index"] not in cache:
        cache[frame["index"]] = frame["pictures"]()
    cam = camreview.best_cam(x, y)
    jpeg = cache[frame["index"]].get(cam)
    if jpeg is None:
        return {"verdict": "unreviewed", "label": "none", "reason": "no %s picture" % cam}
    crop = camreview.crop(jpeg, cam, (x, y, z, size, yaw))
    return reviewer.ask(crop, label, cam, math.hypot(x, y))


ADAPTERS = {"seg": adapter_seg, "bbox": adapter_bbox, "pose": adapter_pose,
            "face": adapter_face, "hand": adapter_hand,
            "drivable": adapter_drivable, "lane": adapter_lane,
            "cuboid3d": adapter_cuboid, "tracking": adapter_tracking,
            "lidar3d": adapter_lidar3d,
            "skeleton": adapter_skeleton,
            "faceskel": adapter_face_skeleton,
            # Same adapter: the model work is identical and only the emission
            # differs, so the two cannot drift apart. adapter_seg branches on
            # a.task, which means the verified polygon path is untouched.
            "segmask": adapter_seg}


# Which tasks honour --ignore-bottom, and what they do with it. The two
# behaviours differ for a reason worth keeping: a mask can be cut off at the
# line, while a cuboid is rigid and can only be kept or dropped whole. The six
# tasks absent from this map ignored the flag SILENTLY, which was the defect.
# test_geometry checks this map against the adapter sources, so it cannot rot.
IGNORE_BOTTOM = {
    "seg": "clips each mask at the line",
    "cuboid3d": "drops a cuboid lying wholly below the line",
}

# What a task that ignores the flag does about the recording car by itself,
# where it does anything. Said along with the warning, so that someone who
# passed the flag for the bonnet learns where the bonnet is handled.
WITHOUT_IGNORE_BOTTOM = {
    "bbox": "bbox has its own answer for the bonnet: a box that sits on the recording "
            "car is scored for review by its place in the frame.",
}


def ignore_bottom_warning(task, frac):
    """Warn when --ignore-bottom would be accepted and then do nothing. Pure.

    A flag that is silently ignored is worse than one that is rejected: the
    caller believes the dashboard was excluded and it was not.
    """
    if not frac or task in IGNORE_BOTTOM:
        return None
    said = ("--ignore-bottom %g has no effect on task %r and is being ignored. "
            "Only these honour it: %s."
            % (frac, task, "; ".join("%s %s" % (k, v)
                                     for k, v in sorted(IGNORE_BOTTOM.items()))))
    return said + (" " + WITHOUT_IGNORE_BOTTOM[task] if task in WITHOUT_IGNORE_BOTTOM else "")


def note(a, frame, level, text):
    """Leave a remark on one frame for the coverage report (--report).

    `level` is one of framecheck.ORDER ("suspect", "incomplete", ...), which can
    raise the frame's status, or "info", which only adds the text. Nothing
    happens when no report was asked for.
    """
    book = getattr(a, "frame_notes", None)
    if book is not None:
        book.setdefault(ck.frame_number(frame), []).append((level, text))


def origin(a, frame, how):
    """Record how this frame's face was made, for the push ledger."""
    book = getattr(a, "face_origins", None)
    if book is not None:
        book[ck.frame_number(frame)] = how


def ledger_notes(shapes, book):
    """Notes for --report from the push ledger: frames whose face an EARLIER
    run made by head crop or refit. A head-crop face nobody has edited since
    the push stays suspect; once edited, a person has had their hands on it
    and it drops to an info line. Pure."""
    seen = {}
    for s in shapes:
        rec = book.get(s.get("id"))
        if not rec or not rec.get("how"):
            continue
        how, edited = seen.get(s.get("frame"), (rec["how"], False))
        seen[s.get("frame")] = (how, edited or rec.get("fp") != ck.shape_fingerprint(s))
    out = {}
    for frame, (how, edited) in seen.items():
        if how == "head crop" and not edited:
            out[frame] = [("suspect", "face came from the head-crop pass in an earlier "
                                      "run and nobody has edited it since")]
        else:
            out[frame] = [("info", "face %s in an earlier run%s"
                           % ("came from the head-crop pass" if how == "head crop" else
                              "was a " + how, "; edited since the push" if edited else ""))]
    return out


def placeholder_joint_ids():
    """Sublabel ids for an offline skeleton run, where no job supplies them."""
    return {n: 10000 + i for i, n in enumerate(COCO17)}


def placeholder_face_ids(table):
    """Sublabel ids for an offline faceskel run, one block of 100 per region."""
    return {lab: {p: 20000 + i * 100 + k for k, p in enumerate(sorted(pts, key=int))}
            for i, (lab, pts) in enumerate(sorted(table.items()))}


def offline_labels(a, label_map):
    """CVAT-shaped label records for an --images run, so the coverage report
    can name skeleton points the same way it does for a real job."""
    out = [{"id": i, "name": n, "sublabels": []} for n, i in label_map.items()]
    by_name = {l["name"]: l for l in out}
    if a.task == "skeleton" and a.skeleton_label in by_name:
        by_name[a.skeleton_label]["sublabels"] = [
            {"id": sid, "name": str(COCO17.index(n) + 1)}
            for n, sid in placeholder_joint_ids().items()]
    if a.task == "faceskel":
        for lab, pts in placeholder_face_ids(a.point_table).items():
            if lab in by_name:
                by_name[lab]["sublabels"] = [{"id": sid, "name": str(p)}
                                             for p, sid in pts.items()]
    return out


def job_report_inputs(host, token, job_id):
    """What the coverage report needs from a job, read-only: its frames, its
    labels, the shapes it holds now, and its task id for the links."""
    meta = ck.get(host, "/api/jobs/%d/data/meta" % job_id, token)
    deleted = {int(x) for x in meta.get("deleted_frames") or []}
    frames = [{"number": n, "name": f.get("name", "")}
              for f, n in zip(meta.get("frames") or [], ck.job_frame_numbers(meta))
              if n not in deleted]
    labels = ck.label_info(host, token, job_id)
    shapes = ck.get(host, "/api/jobs/%d/annotations" % job_id, token).get("shapes", [])
    try:
        task = ck.get(host, "/api/jobs/%d" % job_id, token).get("task_id")
    except Exception as e:                   # links are a convenience, not a need
        print("note: no links in the report, the job record was unreadable (%s)"
              % type(e).__name__, file=sys.stderr)
        task = None
    return frames, labels, shapes, task


def write_report(a, frames, labels, shapes, task=None, notes=None, proposed=()):
    """Judge every frame, write the report to a.report, print one summary line."""
    notes = dict(notes or {})
    if a.job:
        # Earlier runs' head-crop and refit faces, from the push ledger. A
        # frame this run already noted keeps this run's notes, which are newer.
        for frame, extra in ledger_notes(shapes, ck.load_ledger(
                ck.ledger_path(a.host, a.job))).items():
            notes.setdefault(frame, extra)
    rows = framecheck.frame_rows(frames, shapes, labels, notes, proposed)
    link = None
    if task and a.job:
        base = a.host.rstrip("/")
        link = lambda n: "%s/tasks/%d/jobs/%d?frame=%d" % (base, task, a.job, n)  # noqa: E731
    title = ("Coverage of job %d" % a.job) if a.job else ("Coverage of %s" % a.images)
    fmt = "csv" if a.report.lower().endswith(".csv") else "md"
    folder = os.path.dirname(os.path.abspath(a.report))
    os.makedirs(folder, exist_ok=True)
    with open(a.report, "w", encoding="utf-8", newline="") as fh:
        fh.write(framecheck.render(rows, title, link, fmt))
    s = framecheck.summary(rows)
    print("report %s: %d frame(s), %d empty, %d suspect, %d incomplete, %d ok"
          % (a.report, len(rows), s["empty"], s["suspect"], s["incomplete"], s["ok"]),
          file=sys.stderr)
    return rows


def write_plan(a, n_shapes=None):
    """The server-side changes this run would make, in plain words.

    Pure, so what counts as a write is testable rather than scattered through
    main(). An empty list means the run touches nothing on the server, which
    is what --dry-run guarantees and what the offline --images path does
    anyway.
    """
    out = []
    if a.job and a.clear:
        out.append("delete this tool's unedited shapes already in job %d "
                   "(source=auto, or recorded in the ledger)" % a.job)
    if a.job and a.push:
        out.append("add %s shape(s) to job %d as source=%s"
                   % ("N" if n_shapes is None else n_shapes, a.job,
                      getattr(a, "source", "manual")))
    return out


def run_problems(a):
    """Reasons this combination of flags cannot do anything useful.

    Pure, and returned rather than raised, so main() can report them through
    argparse and keep argparse's own exit code and usage text.
    """
    out = []
    if not a.job and not a.images:
        out.append("need --job or --images")
    if (not a.push and not a.clear and not a.stats and not a.dry_run
            and not getattr(a, "preview", None) and not getattr(a, "show", False)
            and not getattr(a, "report", None)):
        out.append("nothing would happen: pass --push, --clear, --stats, "
                   "--dry-run, --preview, --show or --report")
    if getattr(a, "task", None) in POINT_CLOUD_TASKS:
        # Flags whose work is 2D shapes or picks frames apart. Refused rather
        # than ignored, so nobody believes a run did what it never could.
        why = (("preview", "--preview draws on images, and a point cloud has none: "
                           "look at the result in CVAT's 3D view"),
               ("show", "--show draws on images, and a point cloud has none: look "
                        "at the result in CVAT's 3D view"),
               ("clear", "--clear removes shapes and %s writes tracks, so it would "
                         "remove none of them: delete tracks in CVAT" % a.task),
               ("report", "--report judges shapes on images and has nothing to say "
                          "about 3D tracks yet"),
               ("frames", "--frames would cut a sequence apart, and the recording "
                          "car's motion is worked out over whole sequences. "
                          "--limit takes the first N frames"),
               ("skip_annotated", "--skip-annotated would cut a sequence apart, and "
                                  "the recording car's motion is worked out over "
                                  "whole sequences"))
        for flag, text in why:
            if getattr(a, flag, None):
                out.append("%s: %s" % (a.task, text))
        out += ["%s: %s" % (a.task, text) for text in bevfusion_problems(a)]
    return out


def report_only(a):
    """True when --report is the only thing asked of a job: read it, judge it,
    write the report, and never load a model or write to the server. Pure."""
    return bool(getattr(a, "report", None) and a.job and not (
        a.push or a.clear or a.stats or a.dry_run
        or getattr(a, "preview", None) or getattr(a, "show", False)))


def unbuilt_refusal(spec, task_name, model):
    """Why a task that is not ready cannot run, or None if it can. Pure.

    An explicit --model is the override: it says the caller knows the registry
    has nothing and wants to try something anyway.
    """
    if model or spec["status"] not in ("blocked", "unbuilt"):
        return None
    lines = ["task %r is %s: %s" % (task_name, spec["status"], spec["why"])]
    if spec.get("alternatives"):
        lines.append("candidates not yet tried: " + ", ".join(spec["alternatives"]))
    lines.append("pass --model explicitly if you want to try one anyway")
    return "\n".join(lines)


# Tasks whose registry judges run unless --ensemble says otherwise. Only
# bbox: the one task where a judge was measured as a REVIEWER (see box_score).
# The seg judges were measured on people and fell short (B1), and nobody has
# measured the pose judge, so both stay opt-in.
DEFAULT_JUDGED = ("bbox",)


def default_judges(spec, model):
    """The registry judge that checks `model` when --ensemble is not given:
    the first one listed that is not the model itself, as a list of one. Pure.
    [] when the registry lists no judge, or only the model.

    A judge that IS the model can only agree with it, which would confirm
    every box and send none to review. The registry lists its judges in order
    of preference, so whichever detector proposes, another one checks it:
    yolo11s is judged by yolo11n, yolo11n by yolo11s, anything else by
    yolo11s. Until 2026-11-22 the registry held one judge, and naming that
    same model with --model, which is what the guided mode recommended, ran
    with no judge at all.
    """
    mine = os.path.basename(str(model))
    for m in spec.get("judges") or []:
        if os.path.basename(m) != mine:
            return [m]
    return []


# lidar3d is the N1-01A pre-label: its tracks are the model's draft for a person
# to correct, so CVAT records them as source=auto and tags them "(AUTO)". Every
# other task writes samples, which stay source=manual (README, "Shapes are
# written source=manual"). An explicit --source wins either way.
AUTO_SOURCE_TASKS = frozenset({"lidar3d"})


def source_for(task, given=None):
    """What CVAT records as the origin of this run's shapes. Pure."""
    if given:
        return given
    return "auto" if task in AUTO_SOURCE_TASKS else "manual"


def resolve_options(a, spec):
    """Fill in the values derived from the registry and the raw flags. Pure."""
    a.source = source_for(getattr(a, "task", None), getattr(a, "source", None))
    a.model = a.model or spec["default_model"]
    a.wanted = (both_spellings(c.strip() for c in a.classes.split(","))
                if a.classes else None)
    if a.ensemble is None and getattr(a, "task", None) in DEFAULT_JUDGED:
        a.ensemble = default_judges(spec, a.model)
    else:
        # Given explicitly, "" included, which is how to switch it off.
        a.ensemble = ([m.strip() for m in a.ensemble.split(",") if m.strip()]
                      if a.ensemble else [])
    return a


def preview_name(frame):
    """A safe file name for one frame's preview picture: NNN_<frame name>.png."""
    base = os.path.splitext(str(frame["name"]).replace("\\", "/").rsplit("/", 1)[-1])[0]
    base = "".join(c if c.isalnum() or c in "._-" else "_" for c in base) or "frame"
    return "%03d_%s.png" % (frame["index"], base)


def write_preview(frames, shapes, spec, kind, names, out_dir=None, show=False):
    """Draw what a run produced, so it can be looked at before --push.

    One picture per frame, drawn the way demo.py draws its demos, named with
    THIS job's labels (`names` is label id -> name), and anything scored under
    0.5 tagged REVIEW. Pictures go to out_dir, to a window, or both. The data
    rule is the caller's: main() refuses --preview against a remote host
    before it logs in, and a window writes nothing.
    """
    import demo
    flat = shapes
    if kind == "tracks":
        # A track holds one rectangle per frame. Each is drawn with its label
        # and track number, so an identity can be followed from frame to frame.
        flat = []
        for tid, t in enumerate(shapes):
            name = "%s #%d" % (names.get(t["label_id"], "?"), tid)
            for s in t["shapes"]:
                if not s.get("outside"):
                    flat.append(dict(s, label_id=t["label_id"], _name=name))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    showing = show
    for f in frames:
        img, _ = demo.render_shapes(f, flat, spec["shape"], names=names)
        if out_dir:
            cv2.imwrite(os.path.join(out_dir, preview_name(f)), img)
        if showing:
            try:
                cv2.namedWindow("preview", cv2.WINDOW_NORMAL)
                cv2.setWindowTitle("preview", "preview: frame %d of %d (any key: next, "
                                   "Esc: stop)" % (f["index"] + 1, len(frames)))
                cv2.imshow("preview", img)
                if cv2.waitKey(0) == 27:
                    showing = False
            except cv2.error as e:
                print("could not open a preview window: %s" % str(e).strip().splitlines()[-1],
                      file=sys.stderr)
                showing = False
    if show:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    if out_dir:
        print("preview: %d picture(s) in %s" % (len(frames), out_dir), file=sys.stderr)


USAGE = """%(prog)s --task TASK (--job ID | --images DIR) [--push | --dry-run | --stats | ...]
       %(prog)s                              ask step by step instead of taking flags
       %(prog)s --tasks                      what each task is and the model it uses
       %(prog)s --job ID --report FILE       which frames of a job still need a person
       %(prog)s --task TASK --help           only the flags that task reads"""

EPILOG = """examples:
  %(prog)s --task seg --images ./frames --stats          a folder; nothing is sent anywhere
  %(prog)s --task seg --job 123 --user ME --dry-run      a job; prints what WOULD be written
  %(prog)s --task seg --job 123 --user ME --push         writes the shapes into the job
  %(prog)s --job 123 --user ME --report job.md           read-only: what still needs a person

A run needs one of --push, --clear, --stats, --dry-run, --preview, --show or --report.
Add --task NAME to --help to see only the flags that task reads."""


class _Unlisted(object):
    """An argument group whose flags parse as usual and are left out of --help."""

    def __init__(self, group):
        self._group = group

    def add_argument(self, *names, **kw):
        kw["help"] = argparse.SUPPRESS
        return self._group.add_argument(*names, **kw)

    def add_mutually_exclusive_group(self, **kw):
        return _Unlisted(self._group.add_mutually_exclusive_group(**kw))


def help_for_task(argv, reg):
    """The task `--help` should be limited to, or None. Pure.

    `--task face --help` names a task and asks for help in one go. The flags
    of every other task are then noise, so they are left out.
    """
    if "-h" not in argv and "--help" not in argv:
        return None
    for i, arg in enumerate(argv):
        name = None
        if arg == "--task" and i + 1 < len(argv):
            name = argv[i + 1]
        elif arg.startswith("--task="):
            name = arg.split("=", 1)[1]
        if name in reg:
            return name
    return None


def build_parser(reg, for_task=None):
    """The command line's parser, flags grouped in the order a user meets them.

    Until 2026-11-21 the 69 flags were one flat list in the order they had
    been written, the three that make a run do anything (--push, --dry-run,
    --stats) came last, and the generated usage ran to 29 lines, which
    argparse printed in front of every error. Now: what to run, where the
    frames are, what to do with the result, the model, then one section per
    family of tasks.

    With for_task, the sections that task does not read are left out of the
    help. Their flags still parse, so the same parser shape serves both.
    """
    described = ("Pre-annotate a CVAT job or a folder of images. The task you name picks "
                 "the model.")
    if for_task is not None:
        described = ("Flags that --task %s reads. --help without --task lists every flag."
                     % for_task)
    p = argparse.ArgumentParser(usage=USAGE, description=described, epilog=EPILOG,
                                formatter_class=argparse.RawDescriptionHelpFormatter)

    def section(title, tasks=None):
        grp = p.add_argument_group(title)
        if for_task is not None and tasks is not None and for_task not in tasks:
            return _Unlisted(grp)
        return grp

    g = section("what to run")
    g.add_argument("--task", choices=sorted(reg), metavar="TASK",
                   help="what to annotate, one of: " + ", ".join(sorted(reg)))
    g.add_argument("--tasks", action="store_true", help="list tasks and the model each uses")
    g.add_argument("--guide", action="store_true",
                   help="ask step by step instead of taking flags; the same as "
                        "running with no arguments")

    g = section("where the frames are")
    src = g.add_mutually_exclusive_group()
    src.add_argument("--job", type=int, metavar="ID",
                     help="a CVAT job, by the number in its address")
    src.add_argument("--images", metavar="DIR",
                     help="a folder of .jpg, .jpeg or .png files on this computer "
                          "instead (.pcd point clouds for lidar3d); nothing is sent "
                          "anywhere")
    g.add_argument("--host", default="https://cvat.edufun.ai", metavar="URL",
                   help="the CVAT server, default %(default)s. A CVAT of your own "
                        "is usually http://localhost:8080")
    g.add_argument("--user", help="CVAT username for interactive login")
    g.add_argument("--quality", default="compressed", choices=["compressed", "original"],
                   help="which copy of a job's frames to fetch. compressed "
                        "(default) is the frame CVAT re-encoded for its own "
                        "canvas; original is the uploaded file, which is larger")
    g.add_argument("--frames", type=csv_list, default="", metavar="LIST",
                   help="only these frame numbers, for redoing a few frames "
                        "of a job without touching the rest. Applied before "
                        "--limit, and after --skip-annotated")
    g.add_argument("--limit", type=int, metavar="N", help="only the first N frames")
    g.add_argument("--skip-annotated", action="store_true",
                   help="skip frames that already hold a shape, tag or track, "
                        "so imported reference work and anything drawn by "
                        "hand do not end up under a second copy")
    g.add_argument("--cache", metavar="DIR", help="keep frames; local hosts only unless overridden")
    g.add_argument("--allow-local-copy", action="store_true",
                   help="permit --cache or --preview against a non-local host")
    g.add_argument("--force-track", action="store_true",
                   help="run a task against a job from the other COURSE track "
                        "anyway. Nothing to do with object tracking: see "
                        "--tracker and --task tracking for that")

    g = section("what to do with the result")
    g.add_argument("--push", action="store_true", help="write the shapes into the job")
    g.add_argument("--dry-run", action="store_true",
                   help="do everything except change the server: run the model, "
                        "validate the shapes, then print what WOULD be written. "
                        "It overrides --push and --clear rather than combining "
                        "with them, so a dry run can never write.")
    g.add_argument("--stats", action="store_true", help="per-class counts at the end")
    g.add_argument("--preview", metavar="DIR",
                   help="write one picture per frame into DIR with the shapes "
                        "drawn and review shapes tagged, to look at before "
                        "--push. Local CVAT and image folders only, unless "
                        "--allow-local-copy: a remote platform's frames stay on it")
    g.add_argument("--show", action="store_true",
                   help="show the same pictures in a window instead, one frame "
                        "at a time (any key: next, Esc: stop). Nothing is "
                        "written, so it works against any host")
    g.add_argument("--report", metavar="FILE",
                   help="write a coverage report: every frame of the job sorted "
                        "into empty / suspect / incomplete / ok, with a CVAT link "
                        "and what to do. .md or .csv. Alone with --job it only "
                        "reads the job (no model, no write); with a run it covers "
                        "what the run added or would add")
    g.add_argument("--clear", action="store_true",
                   help="delete this tool's earlier shapes first: source=auto "
                        "ones, and the ones the local ledger recorded that "
                        "nobody has edited since. Edited, imported and "
                        "hand-drawn shapes stay")
    g.add_argument("--clear-frames", type=csv_list, default="", metavar="LIST",
                   help="limit --clear to these frame numbers, so a run that "
                        "went wrong on a few frames can be redone without "
                        "throwing away the ones that came out right. "
                        "Imported and hand-drawn shapes are never touched "
                        "either way")
    g.add_argument("--yes", action="store_true", help="skip the --clear confirmation")
    g.add_argument("--source", choices=("manual", "auto"), default=None,
                   help="what CVAT records as the shapes' origin. Default: auto "
                        "for lidar3d, the N1-01A pre-label, so its tracks show "
                        "\"(AUTO)\" as the model's draft; manual for every other "
                        "task, which shows no tag on the canvas")

    g = section("the model")
    g.add_argument("--model", help="override the task's default model. Read by bbox, cuboid3d, pose, "
                        "seg, segmask, skeleton and tracking; the MediaPipe and "
                        "TwinLiteNet tasks have one model each, and lidar3d loads "
                        "only the checkpoint whose SHA-256 it knows")
    g.add_argument("--trust-weights", action="store_true",
                   help="allow loading .pt weights from a publisher not on the trusted list. "
                        "A .pt is a pickle and loading it executes code, so check the repo first.")
    g.add_argument("--classes", metavar="LIST",
                   help="only emit these comma-separated class names")
    g.add_argument("--conf", type=float, default=0.25, metavar="C",
                   help="detector confidence threshold. Read by bbox, cuboid3d, pose, "
                        "skeleton, tracking, and by faceskel for its head model")
    g.add_argument("--ignore-bottom", type=float, default=0.0, metavar="FRAC",
                   help="leave the bottom FRAC unlabelled, for the dashboard or "
                        "bonnet. Only two tasks honour it and they differ: seg "
                        "CLIPS each mask at the line, cuboid3d DROPS a cuboid "
                        "lying wholly below it, because a mask can be cut and a "
                        "rigid box cannot. Passing it to any other task prints a "
                        "warning and does nothing. bbox flags a box on the "
                        "recording car's bonnet without it.")

    g = section("which label the shapes go to", ("pose", "face", "hand", "skeleton", "lane"))
    g.add_argument("--point-label", metavar="NAME",
                   help="pose, face, hand: which job label holds the points")
    g.add_argument("--skeleton-label", default="person", metavar="NAME",
                   help="skeleton: which job label the skeleton hangs on")
    g.add_argument("--lane-label", metavar="NAME",
                   help="lane: which of the 8 lane/ classes to assign")

    g = section("judges: a second model checks the first", ("seg", "segmask", "bbox", "pose"))
    g.add_argument("--ensemble", metavar="LIST",
                   help="seg, bbox, pose: comma-separated judge models. The main model "
                        "proposes, these vote. bbox runs one registry judge by default "
                        "(yolo11n.pt checks the default yolo11s.pt, and yolo11s.pt checks any "
                        "other --model) and writes score 1.0 to a box the judge also finds, "
                        "0.4 to one it does not; pass --ensemble \"\" to switch that off. For seg "
                        "pick DIFFERENT architectures: two Mask2Formers agree 83%% and add "
                        "nothing, whereas SegFormer vs Mask2Former agree 70%% and genuinely "
                        "disagree.")
    g.add_argument("--min-agreement", type=float, default=0.0, metavar="F",
                   help="drop a region unless this fraction of judge pixels backs it. "
                        "Default 0 = reject nothing, only report. Measured per class, "
                        "car sits near 0.96 but sidewalk near 0.30, both legitimately, "
                        "so a global cut-off deletes real regions. Raise it only "
                        "together with --classes limited to object classes.")
    g.add_argument("--iou-match", type=float, default=0.5, metavar="F",
                   help="bbox ensemble: IoU at which a judge box counts as the same object")
    g.add_argument("--kp-tol", type=float, default=0.25, metavar="F",
                   help="pose ensemble: joint displacement counted as full disagreement, as a "
                        "fraction of the person's bounding-box diagonal. 0.25 is measured, not "
                        "guessed: two pose models placed joints 0.038-0.058 apart on real "
                        "people but 0.396 apart on a hand they both mistook for a person. "
                        "Small sample (n=3), but a 7x separation.")

    g = section("a detector vouches for what was found", ("seg", "segmask", "cuboid3d"))
    g.add_argument("--corroborate-classes", type=csv_list,
                   default=DEFAULT_CORROBORATE, metavar="LIST",
                   help="seg/segmask/cuboid3d: classes a DETECTOR must vouch for. A region "
                        "it confirms gets score 1.0; one it does not gets 0.4 and "
                        "shows up in CVAT under Filters -> Score < 0.5. Default: "
                        "every class a detector can name. Measured on people (0 of "
                        "7 hallucinations confirmed, 7 of 12 real ones) and on "
                        "vehicles (3 left unconfirmed, all 3 wrong). Empty string "
                        "turns it off")
    g.add_argument("--strict-classes", type=csv_list, default="", metavar="LIST",
                   help="seg/segmask/cuboid3d: DROP an unconfirmed region of these classes "
                        "instead of flagging it. Precision first, at a stated "
                        "cost: on the measured fixtures strict person removed all "
                        "7 hallucinations and 5 of 12 real people with them")
    g.add_argument("--corroborate-model", default="yolo11s.pt", metavar="WEIGHTS",
                   help="seg/segmask/cuboid3d: the detector that does the vouching")
    g.add_argument("--corroborate-conf", type=float, default=0.05, metavar="C",
                   help="seg/segmask/cuboid3d: detector confidence floor for vouching. Low "
                        "on purpose: across every threshold measured the detector "
                        "never vouched for a hallucination, and dropping from 0.25 "
                        "to 0.05 raised real people confirmed from 3 to 7 of 12")

    g = section("outlines", ("seg", "segmask", "drivable", "lane"))
    g.add_argument("--min-area", type=float, default=200.0, metavar="PX",
                   help="seg, segmask, drivable: drop a region smaller than this "
                        "many pixels")
    g.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON, metavar="FRAC",
                   help="seg, segmask, lane: outline simplification as a fraction of the "
                        "outline's length. Default 0.0007: measured a third less "
                        "export error than 0.0015 for 38%% more vertices; raise it "
                        "for lighter polygons. drivable has --area-epsilon")

    g = section("seg and segmask: people the segmenter left out", ("seg", "segmask"))
    g.add_argument("--recover-misses", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="seg/segmask: add a person the detector sees but the "
                        "segmenter left out, when a SECOND segmenter outlines "
                        "it. Real geometry or nothing: where no second model "
                        "has the person, it is reported for drawing by hand "
                        "rather than invented as a box. Recoveries get score "
                        "0.4. --no-recover-misses skips the second model")
    g.add_argument("--recover-model",
                   default="nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
                   metavar="MODEL", help="seg/segmask: the second segmenter")
    g.add_argument("--recover-conf", type=float, default=0.25, metavar="C",
                   help="seg/segmask: detector confidence floor for ADDING a "
                        "person. Higher than --corroborate-conf on purpose: a "
                        "wrong addition is a new error, a wrong vouch is not")
    g.add_argument("--recover-min-share", type=float, default=0.30, metavar="F",
                   help="seg/segmask: share of the detector box the second "
                        "segmenter must call person before it is recovered")

    g = section("seg and segmask: classes the detector corrects", ("seg", "segmask"))
    g.add_argument("--repair-classes", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="seg/segmask: let the detector correct two classes the "
                        "segmenter gets wrong on streets full of scooters. A person "
                        "region that fits a detector person on a two-wheeler is "
                        "written as rider, and a bicycle or motorcycle region that "
                        "only the other kind of detector box covers is written as "
                        "that kind. Measured on 70 photos: 42 of 44 wrong "
                        "two-wheelers put right and 2 pedal cyclos made wrong; of 99 "
                        "riders called person, 35 written rider with no pedestrian "
                        "among them and 38 more flagged along with 7 pedestrians. "
                        "Every two-wheeler change and every rider on thin evidence "
                        "is scored 0.4 for review. --no-repair-classes writes the "
                        "segmenter's classes as they come")

    g = section("bbox", ("bbox",))
    g.add_argument("--riders", action=argparse.BooleanOptionalAction, default=True,
                   help="bbox: call a person on a bicycle or motorcycle a rider, when the "
                        "job has that label and the detector has no rider class of its "
                        "own. A call on thin evidence is scored 0.4 for review. Measured "
                        "on 156 riders: 70 confirmed with no pedestrian among them, 49 "
                        "more flagged along with 5 pedestrians. --no-riders leaves "
                        "everyone a pedestrian, as it was before 2026-11-21")

    g = section("joints the pose model saw", ("pose", "skeleton", "faceskel"))
    g.add_argument("--kp-conf", type=float, default=0.5, metavar="C",
                   help="skeleton, pose: a joint scoring below this counts as "
                        "not seen. skeleton marks it outside and keeps its "
                        "place, because the elements are positional; pose "
                        "leaves it out of the points list, because a points "
                        "shape cannot say a point is hidden. 0 keeps every "
                        "joint. faceskel --head-crop uses the same floor for "
                        "the head joints it trusts")
    g.add_argument("--min-joints", type=int, default=DEFAULT_MIN_JOINTS, metavar="N",
                   help="skeleton, pose: discard a figure with fewer than N "
                        "joints seen. Measured: figures with 0-2 were slivers "
                        "at the frame edge, a pair of arms or a raised fist; "
                        "figures with 3-4 were real people seen in part, which "
                        "5 used to drop")

    g = section("skeleton", ("skeleton",))
    g.add_argument("--hidden", choices=["outside", "occluded"],
                   default="outside",
                   help="skeleton: how to record a joint the model could not "
                        "see. outside exports as COCO v=0, not labelled. "
                        "occluded exports as v=1, labelled but not visible, "
                        "and keeps the model's estimate, which is what the "
                        "course guideline asks for when a joint is hidden but "
                        "can still be placed. Under either one a point the "
                        "model put outside the picture is recorded outside")
    g.add_argument("--sides", choices=["image", "model"], default="image",
                   help="skeleton: image (default) puts each R joint on the "
                        "picture's right and each L joint on its left, as the "
                        "course guideline requires for every pose; model keeps "
                        "the pose model's anatomical left and right")

    g = section("face, faceskel and hand", ("face", "faceskel", "hand"))
    g.add_argument("--max-subjects", type=int, default=10, metavar="N",
                   help="face, faceskel, hand: how many subjects to look for per frame")
    g.add_argument("--hand-conf", type=float, default=DEFAULT_HAND_CONF, metavar="C",
                   help="hand: a second pass at this detection and presence "
                        "confidence adds hands MediaPipe's default 0.5 misses, "
                        "each scored 0.4 for review; hands the default finds "
                        "are unchanged. Measured: 4 of 5 visible hands on the "
                        "fixtures instead of 2. 0.5 or more turns the pass off")

    g = section("faceskel", ("faceskel",))
    g.add_argument("--point-map", metavar="FILE",
                   help="faceskel: a JSON {label: {point: landmark index}} "
                        "table, replacing the measured default in FACE50")
    g.add_argument("--face-conf", type=float, default=DEFAULT_FACE_CONF,
                   metavar="C",
                   help="faceskel: mediapipe's detection and presence floor. "
                        "See DEFAULT_FACE_CONF for the measurement")
    g.add_argument("--face-upscale", type=int, default=1, metavar="N",
                   help="faceskel: detect on a copy N times larger. Measured "
                        "on the same frames, 2x found no extra face at any "
                        "floor, so this is here to try, not to rely on")
    g.add_argument("--head-crop", action="store_true",
                   help="faceskel: where no face is found in the whole frame, "
                        "look again inside a crop around each head a POSE "
                        "model locates. Off by default because it can only "
                        "add faces, and an added face is the one most worth "
                        "reviewing; the run names the frames it came from")
    g.add_argument("--crop-turns", default="20,40", metavar="LIST",
                   help="faceskel: angles (both ways) to turn a head crop when "
                        "it finds no face upright, whatever tilt the pose model "
                        "saw. \"\" turns only by the pose model's tilt, as before")
    g.add_argument("--no-refit", dest="refit", action="store_false",
                   help="faceskel: keep the first fit of a face even when it "
                        "breaks a guideline rule. By default a 2x copy and the "
                        "head crops are tried, and the same face with fewer "
                        "rules broken is used instead")
    g.add_argument("--no-rescue-check", dest="rescue_check", action="store_false",
                   help="faceskel: keep head-crop faces that break a guideline "
                        "rule. By default they are dropped, because on job "
                        "1819 3 of 7 head-crop faces were badly wrong")
    g.add_argument("--head-model", default="yolo11n-pose.pt", metavar="WEIGHTS",
                   help="faceskel: the pose model that locates a head for "
                        "--head-crop. Only its nose, eye and ear joints are "
                        "used, and none of its output reaches the shapes")
    g.add_argument("--head-margin", type=float, default=2.2, metavar="F",
                   help="faceskel: head crop side as a multiple of the spread "
                        "of those joints, which is about the width of a face")

    g = section("lane", ("lane",))
    g.add_argument("--min-lane-pixels", type=int, default=120, metavar="N",
                   help="lane: ignore blobs smaller than this many pixels")
    g.add_argument("--lane-step", type=int, default=12, metavar="N",
                   help="lane: sample the centre line every N pixels")

    g = section("drivable", ("drivable",))
    g.add_argument("--area-blur", type=float, default=DEFAULT_AREA_BLUR, metavar="SIGMA",
                   help="drivable: round each area's blocky edge (sigma in px at "
                        "the model's 640 px width). 0 keeps the raw blocks. See "
                        "DEFAULT_AREA_BLUR for the measurement")
    g.add_argument("--area-epsilon", type=float, default=DEFAULT_AREA_EPSILON,
                   metavar="FRAC",
                   help="drivable: polygon simplification as a fraction of the "
                        "outline's length; areas are large and smooth, so this "
                        "sits above --epsilon")

    g = section("cuboid3d", ("cuboid3d",))
    g.add_argument("--hfov", type=float, default=81.0, metavar="DEG",
                   help="cuboid: assumed horizontal field of view, used to build the P2 "
                        "intrinsics the model requires as an input. CVAT frames carry no "
                        "calibration, so this is a GUESS. 81 matches KITTI (f=721.5 at "
                        "width 1242). Metric depth scales with it directly; the projected "
                        "cuboid is far less sensitive, which is why this task emits corners.")

    g = section("tracking", ("tracking",))
    g.add_argument("--tracker", default="bytetrack.yaml",
                   metavar="YAML",
                   help="tracking: which ultralytics tracker to associate "
                        "identities with. bytetrack.yaml is motion only and "
                        "fast; botsort.yaml adds appearance re-identification, "
                        "which holds an identity better through an occlusion "
                        "and runs slower")
    g.add_argument("--track-gate", type=float, default=90.0, metavar="PX",
                   help="tracking: after a detection gap, an object that "
                        "reappears further than this (or 0.55x its height, "
                        "whichever is larger) is treated as a different "
                        "object and the track is cut. Measured on the Day 5 "
                        "MOT lab: a gate that grew with the miss count "
                        "bridged an 810 px teleport between two people")
    g.add_argument("--min-track-frames", type=int, default=3, metavar="N",
                   help="tracking: discard an identity seen on fewer than N "
                        "frames. A one or two frame track is usually a false "
                        "positive the tracker never confirmed, and costs an "
                        "annotator more to delete than it saves")

    g = section("lidar3d", ("lidar3d",))
    g.add_argument("--lidar-min-score", type=_min_score_arg, default=None,
                   metavar="LIST",
                   help="lidar3d: the best box score a track needs to be written, "
                        "per group, as GROUP=SCORE pairs; the groups not named keep "
                        "their default, and off leaves a group out. Default, for the "
                        "fine-tuned weights: vehicle=0.6,barrier=0.55,pedestrian=0.65,"
                        "two_wheels=off, chosen on nuScenes val (track3d.MIN_SCORE). The "
                        "published weights get their own floors, measured on job 2801 "
                        "(track3d.MIN_SCORE_PUBLISHED); pairs given here change the "
                        "fine-tuned defaults")
    g.add_argument("--lidar-min-boxes", type=int, default=track3d.MIN_BOXES,
                   metavar="N",
                   help="lidar3d: a vehicle track needs N boxes unless it starts on "
                        "its sequence's first frame or ends on its last. Measured: "
                        "the mid-sequence 2-box vehicle tracks held no real vehicle")
    g.add_argument("--lidar-judge", action=argparse.BooleanOptionalAction, default=True,
                   help="lidar3d: a second LiDAR model (PointPillars) must also see a "
                        "vehicle or barrier track before it is written. Measured on job "
                        "2801: it dropped 5 of 111 tracks, 4 of them wrong and 1 a real "
                        "barrier seen on one frame (track3d.CONFIRM). --no-lidar-judge "
                        "writes without it")
    g.add_argument("--lidar-review", action="store_true",
                   help="lidar3d: Claude looks at each track's camera picture; a track it "
                        "calls not real is not written, one it calls another class takes "
                        "that class. Sends one crop per track to Anthropic's API and costs "
                        "about $0.01 a track; the key comes from ANTHROPIC_API_KEY or a "
                        "prompt. Measured on job 2801 against 92 tracks judged by eye: 47 of "
                        "48 real ones called real, 23 of 30 wrong ones not real (camreview.py)")
    g.add_argument("--allow-nonempty-job", action="store_true",
                   help="lidar3d: push even though the job already holds tracks, shapes or "
                        "tags. Without it such a push stops before the model runs, because "
                        "lidar3d only adds and its tracks would sit on top of that work "
                        "(job 2620, 2026-11-26: 87 tracks landed on 646)")
    g.add_argument("--lidar-bevfusion", action="store_true",
                   help="lidar3d: off by default. Detects with a BEVFusion LiDAR model in place "
                        "of CenterPoint (--model is not read), fuses its boxes with the second "
                        "model's before linking, links from lower scores, takes a track's size "
                        "from its 3 best boxes, writes a track that stands still at one centre "
                        "and each track as the fewest keyframes CVAT interpolates back, with "
                        "floors vehicle 0.55, barrier 0.40, pedestrian 0.45, two_wheels 0.45. "
                        "Needs spconv (a Python with it, see README), a CUDA GPU and the second "
                        "model, so not with --no-lidar-judge, --lidar-min-score or "
                        "--lidar-min-boxes; not measured together with --lidar-review. "
                        "Replayed on 75 held-out "
                        "nuScenes scenes: 10.4%% fewer correction actions than the default, "
                        "counted for an annotator who wastes none, not timed with people "
                        "(bevfusion3d.py, pipeline3d.py)")
    return p


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    ck.safe_console()
    # No arguments used to be an error ("--task is required"). It now starts
    # the guided mode, which asks the questions and then runs this same
    # function with the flags it built, so it cannot drift from the CLI.
    if not argv:
        import guide
        return guide.run(main)
    reg = load_registry()
    p = build_parser(reg)
    limited = help_for_task(argv, reg)
    if limited:
        build_parser(reg, for_task=limited).print_help()
        return 0
    a = p.parse_args(argv)

    if a.guide:
        import guide
        return guide.run(main)
    if a.tasks:
        return print_registry(reg)
    if report_only(a):
        # Read-only by construction: no model, no frames, no write. It judges
        # whatever the job holds, so it also reports on hand-labelled jobs.
        token = ck.token_for(a.host, a.user)
        write_report(a, *job_report_inputs(a.host, token, a.job))
        return 0
    if not a.task:
        p.error("--task is required (or --tasks to list them)")

    spec = reg[a.task]
    refusal = unbuilt_refusal(spec, a.task, a.model)
    if refusal:
        raise SystemExit(refusal)
    resolve_options(a, spec)
    idle = idle_trust_note(a, spec)
    if idle:
        print(idle, file=sys.stderr)
    if a.task == "faceskel":
        a.point_table = load_point_map(a.point_map) if a.point_map else FACE50

    warning = ignore_bottom_warning(a.task, a.ignore_bottom)
    if warning:
        print("WARNING: " + warning, file=sys.stderr)

    # Reported through argparse, not raised, so the exit code and the usage
    # text stay whatever argparse produces. The order matters: the unbuilt
    # refusal above comes first, as it always has.
    for problem in run_problems(a):
        p.error(problem)
    if a.task in POINT_CLOUD_TASKS and getattr(a, "lidar_bevfusion", False):
        # Before any login or frame: without spconv, or without a CUDA GPU for
        # its sparse convolutions, the run cannot detect anything.
        import bevfusion3d
        bevfusion3d.require_spconv()
        bevfusion3d.require_cuda()
        bevfusion3d.require_weights(beside_script(os.path.join("models", bevfusion3d.WEIGHTS)))

    token = None
    if a.job:
        ck.enforce_data_policy(a.host, a.cache, None, a.allow_local_copy,
                               preview=a.preview)
        token = ck.token_for(a.host, a.user)
        # Every adapter writes 2D image geometry, so a 3D point-cloud job can
        # receive none of them correctly. This used to be checked only for the
        # cuboid task, which left the same hazard open for every other one:
        # CVAT accepts 2D coordinates on a 3D job without complaint and reads
        # them as metres.
        dim = ck.job_dimension(a.host, token, a.job)
        why = ck.dimension_verdict(dim, a.task, spec["shape"],
                                   spec.get("dimension", "2d"))
        if why:
            raise SystemExit("refusing to write to job %d: %s The server "
                             "would accept it silently, so this run stops "
                             "here." % (a.job, why))
        if dim is None:
            print("WARNING: could not read the dimension of job %d. If it is a "
                  "3D point-cloud task then every shape below is the wrong "
                  "kind of geometry and the server will not say so." % a.job,
                  file=sys.stderr)
        else:
            print("job %d is %s, which suits %s"
                  % (a.job, dim, spec["shape"]), file=sys.stderr)
        if spec.get("dimension") == "3d":
            why = nonempty_refusal(a, ck.get(a.host, "/api/jobs/%d/annotations" % a.job, token))
            if why:
                raise SystemExit(why)
        only = ([int(x) for x in a.clear_frames] if a.clear_frames else None)
        if a.clear and a.dry_run:
            print("DRY RUN: would delete this tool's unedited shapes already in "
                  "job %d%s, and has not."
                  % (a.job, "" if only is None else " on frame(s) %s" % only),
                  file=sys.stderr)
        elif a.clear:
            def ask(n_auto, n_manual):
                if a.yes:
                    return True
                return input("delete %d of this tool's shapes from job %d? %d others "
                             "stay. [y/N] " % (n_auto, a.job, n_manual)
                             ).strip().lower() in ("y", "yes")
            print("cleared %d"
                  % ck.clear_auto_shapes(a.host, token, a.job, ask, frames=only,
                                         ledger=ck.ledger_path(a.host, a.job)),
                  file=sys.stderr)
            if not a.push:
                return 0
        if spec.get("dimension") == "3d":
            # Point clouds come as uploaded, whatever --quality says.
            frames = ck.fetch_clouds(a.host, token, a.job, a.cache)
        else:
            frames = ck.fetch_frames(a.host, token, a.job, a.quality, a.cache)
        # Kept whole for the push, which turns frame indexes into this job's
        # CVAT frame numbers however the list is narrowed below.
        job_frames = frames
        label_map = ck.label_ids(a.host, token, a.job)
        if a.skip_annotated:
            # annotated_frames answers in CVAT frame numbers.
            busy = ck.annotated_frames(a.host, token, a.job)
            keep = [f for f in frames if ck.frame_number(f) not in busy]
            print("--skip-annotated: %d of %d frames already hold an "
                  "annotation, %d frame(s) left"
                  % (len(frames) - len(keep), len(frames), len(keep)),
                  file=sys.stderr)
            frames = keep
        # A skeleton's elements are bound to SUBLABEL ids, which only the
        # server knows. Without this the adapters fall back to the
        # placeholders they use offline, which belong to no job: CVAT either
        # refuses the push or, worse, takes the wrong label.
        if a.task == "skeleton":
            _, subs = ck.skeleton_label_ids(a.host, token, a.job,
                                            a.skeleton_label)
            try:
                a.joint_ids = ck.align_sublabels(subs, COCO17)
            except ValueError as e:
                raise SystemExit("job %d, label %r: %s"
                                 % (a.job, a.skeleton_label, e))
            print("label %r: %d joint(s) bound to this job's sublabels"
                  % (a.skeleton_label, len(a.joint_ids)), file=sys.stderr)
        if a.task == "faceskel":
            a.face_ids = {}
            for lab, pts in sorted(a.point_table.items()):
                _, subs = ck.skeleton_label_ids(a.host, token, a.job, lab)
                try:
                    a.face_ids[lab] = ck.align_sublabels(subs,
                                                         sorted(pts, key=int))
                except ValueError as e:
                    raise SystemExit("job %d, label %r: %s" % (a.job, lab, e))
            print("%d label(s), %d point(s) bound to this job's sublabels"
                  % (len(a.face_ids),
                     sum(len(v) for v in a.face_ids.values())),
                  file=sys.stderr)
    else:
        try:
            if spec.get("dimension") == "3d":
                frames = ck.local_clouds(a.images)
            else:
                frames = ck.local_frames(a.images)
        except ck.BadInput as e:
            raise SystemExit(str(e))
        label_map = {n: i for i, n in enumerate(CITYSCAPES19 + BDD_DET + BDD_AREA + BDD_LANE)}
        if spec.get("dimension") == "3d":
            label_map = {n: 70000 + i for i, n in enumerate(LIDAR_LABELS)}
        if a.task in POINT_TASK_LABEL:
            # No job, so the task's own label, or the one --point-label
            # names, stands in. Its id is a placeholder like every other
            # offline id.
            label_map.setdefault(a.point_label or POINT_TASK_LABEL[a.task], 80000)
        if a.task == "faceskel":
            # Offline there is no job to read labels from, so the point
            # table's own label names stand in. The ids are positional and
            # mean nothing to any server, which is the same deal as every
            # other task's offline label_map.
            label_map.update({lab: 90000 + i
                              for i, lab in enumerate(sorted(a.point_table))})
    # The whole job's frame count, before --frames and --limit narrow the list.
    # A 3D track ends with an outside shape on the frame after its last unless
    # that is the JOB's last frame, so this is the count its terminator rule
    # needs: a --limit run that stops mid-job must still close its tracks.
    a.total_frames = len(job_frames) if a.job else len(frames)
    if a.frames:
        frames = frames_wanted(frames, [int(x) for x in a.frames])
        print("--frames: %d frame(s) selected" % len(frames), file=sys.stderr)
    if a.limit:
        frames = frames[:a.limit]

    check_track(frames, spec, a.task, a.force_track)
    shown_model = a.model
    if a.task in POINT_CLOUD_TASKS and getattr(a, "lidar_bevfusion", False):
        import bevfusion3d      # imported above already; --model is not read with this flag
        shown_model = "models/" + bevfusion3d.WEIGHTS + " (--lidar-bevfusion)"
    print("task %s | shape %s | model %s | %d frames"
          % (a.task, spec["shape"], shown_model, len(frames)), file=sys.stderr)
    t0 = time.time()
    a.face_origins = {}
    if a.report:
        a.frame_notes = {}
    shapes, totals = ADAPTERS[a.task](frames, label_map, a)
    dt = time.time() - t0
    # A track is not a shape and does not go in the same array of the payload.
    # The registry says which a task produces, so the decision lives next to
    # the task definition rather than in an if-statement that has to be found.
    kind = spec.get("kind", "shapes")
    noun = "track" if kind == "tracks" else "shape"
    # Which frame count a track's terminator is checked against. The 2D
    # tracking task closes its tracks against the frames it ran on and is
    # left as it was; a 3D task closes them against the whole job.
    track_frames = a.total_frames if spec.get("dimension") == "3d" else len(frames)
    print("\n%d %ss over %d frames in %.1fs (%.2fs/frame)"
          % (len(shapes), noun, len(frames), dt, dt / max(len(frames), 1)),
          file=sys.stderr)
    if a.stats:
        for k in sorted(totals, key=lambda k: -totals[k]):
            print("  %-16s %4d" % (k, totals[k]), file=sys.stderr)
    if a.preview or a.show:
        names = {v: k for k, v in label_map.items()}
        write_preview(frames, shapes, spec, kind, names, a.preview, a.show)

    if a.dry_run:
        # Validate here rather than on the server, so a dry run tells you
        # whether the real one would be rejected.
        print("", file=sys.stderr)
        print("DRY RUN: nothing was sent to the server.", file=sys.stderr)
        try:
            if kind == "tracks":
                # A frame count is passed so the terminator rule is checked:
                # without it a track that ends early is accepted here and
                # then held open by CVAT to the end of the task.
                ck.validate_tracks(shapes, track_frames)
            else:
                ck.validate_shapes(shapes)
            print("  %d %s(s) pass validation" % (len(shapes), noun),
                  file=sys.stderr)
        except ValueError as e:
            print("  VALIDATION WOULD FAIL: %s" % e, file=sys.stderr)
        plan = write_plan(a, len(shapes))
        for line in plan:
            print("  would %s" % line, file=sys.stderr)
        if not plan:
            print("  neither --push nor --clear was given, so a real run would "
                  "write nothing either", file=sys.stderr)
    elif a.push and a.job:
        if kind == "tracks":
            n = ck.push_tracks(a.host, token, a.job,
                               ck.with_source(shapes, a.source), track_frames,
                               frames=job_frames)
        else:
            n = ck.push_shapes(a.host, token, a.job, shapes, frames=job_frames,
                               source=a.source,
                               ledger=ck.ledger_path(a.host, a.job),
                               origins=a.face_origins)   # keyed by CVAT frame number
        print("pushed %d %ss into job %d" % (n, noun, a.job), file=sys.stderr)
        # verify_push counts loose shapes, which reads as an empty job after a
        # push of tracks; verify_tracks reads the tracks back (its docstring).
        said = (ck.verify_tracks(a.host, token, a.job) if kind == "tracks"
                else ck.verify_push(a.host, token, a.job))
        print("server says: %s" % said, file=sys.stderr)
    elif a.push:
        print("--push needs --job", file=sys.stderr)
    if a.report:
        pushed = bool(a.push and a.job and not a.dry_run)
        # Tracks are judged by nothing here yet, so a tracking run reports
        # only what the job already holds.
        mine = shapes if kind != "tracks" else []
        if a.job:
            jf, labels, held, task = job_report_inputs(a.host, token, a.job)
            write_report(a, jf, labels, held, task, a.frame_notes,
                         () if pushed else ck.to_job_frames(mine, job_frames))
        else:
            write_report(a, [{"number": f["index"], "name": f["name"]} for f in frames],
                         offline_labels(a, label_map), [], None, a.frame_notes, mine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
