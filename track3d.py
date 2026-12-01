"""3D tracks from per-sweep boxes, for a point-cloud job that wants Track boxes.

The course's 3D guideline asks for TRACKS, not per-frame boxes: one track_id
per object across the sequence, its size locked (within 5% per side), its yaw
changing smoothly, kept through short occlusions (up to 6 keyframes) and ended
when it leaves the range. A detector sees one sweep at a time, so this module
links its boxes.

Each sweep is in the moving sensor's own frame, so a parked car "moves" from
one sweep to the next by however far the recording car drove. The sweeps carry
no pose, so the pose is estimated here by aligning each sweep with the one
before (2D: x, y and yaw, on the points above the ground), and the boxes are
linked in the frame of the sequence's first sweep, then put back.

Everything here is numpy (scipy's KD-tree for the alignment, shapely for box
overlaps).
"""
import math

import numpy as np

# The detector's classes, grouped into objects that can be the same thing seen
# twice: a van it calls car in one sweep and truck in the next is one vehicle.
GROUPS = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle", "trailer": "vehicle",
          "construction_vehicle": "vehicle", "motorcycle": "two_wheels",
          "bicycle": "two_wheels", "pedestrian": "pedestrian", "barrier": "barrier"}
# How far a box may sit from where its track was predicted to be, in metres,
# for a track whose speed is known from its own boxes. CenterPoint's own
# nuScenes tracker uses 4 / 5.5 / 1 / 13 / 3 for car / bus / pedestrian /
# motorcycle / bicycle; the recording car's own motion is taken out first.
GATE = {"vehicle": 4.0, "two_wheels": 3.0, "pedestrian": 1.5, "barrier": 1.0}
# The same for a track with one box so far, whose speed is not known yet: how
# far the thing could have gone in one 0.5 s frame. The detector's own velocity
# is NOT used for this. MEASURED 2026-11-23 on job 2801: from one sweep it
# reports 0.03 of the speed a vehicle really moved at (median over 107 linked
# pairs that moved faster than 2 m/s); it was trained on ten sweeps and reads
# motion from their smear, which one sweep does not have. With its velocity the
# car ahead of the recording car became a new track on every frame.
FIRST_GATE = {"vehicle": 8.0, "two_wheels": 4.0, "pedestrian": 1.5, "barrier": 1.0}
FRAME_DT = 0.5          # seconds between frames, from the guideline
MAX_GAP = 6             # missed frames a track survives (the guideline's 6 keyframes)
# Two boxes of one GROUP in one sweep whose footprints overlap by more than
# this (bird's-eye IoU) are one object, and only the higher-scoring box is
# linked. CenterPoint removes duplicates within each of its heads, and car,
# truck and bus are three different heads, so one van can come out as a car
# AND a truck in the same sweep. MEASURED 2026-11-26 on job 2801: 126 car+truck
# box pairs overlapping above 0.3, 28 of them with both boxes at 0.3 or more,
# which is enough to start a second track. The tool then wrote 11 pairs of
# tracks lying on top of each other (job 2852: 3 pairs).
SAME_OBJECT_IOU = 0.3


# --------------------------------------------------------------------------
# where the recording car went
# --------------------------------------------------------------------------

def ground_z(points):
    """The ground's height: the commonest z among points 3-20 m away. Pure."""
    r = np.hypot(points[:, 0], points[:, 1])
    z = points[(r > 3) & (r < 20), 2]
    if len(z) < 50:
        return float(np.median(points[:, 2])) if len(points) else 0.0
    hist, edges = np.histogram(z, bins=np.arange(-6.0, 6.01, 0.1))
    k = int(hist.argmax())
    return float((edges[k] + edges[k + 1]) / 2)


def structure(points, cell=0.3, near=3.0, far=60.0):
    """The x, y of the points that stand above the ground, one per cell. Pure.

    These are what the alignment matches: walls, poles, parked cars, trees.
    The ground is left out because it looks the same everywhere, and so are
    the points on the recording car itself (within `near` metres).
    """
    g = ground_z(points)
    r = np.hypot(points[:, 0], points[:, 1])
    keep = (r > near) & (r < far) & (points[:, 2] > g + 0.4) & (points[:, 2] < g + 4.0)
    p = points[keep, :2].astype(np.float64)
    if not len(p):
        return p
    _, idx = np.unique(np.floor(p / cell).astype(np.int64), axis=0, return_index=True)
    return p[np.sort(idx)]


def rigid(yaw, tx, ty):
    """3x3 homogeneous matrix of a 2D rotation by yaw then a shift. Pure."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, tx], [s, c, ty], [0.0, 0.0, 1.0]])


def apply(T, xy):
    xy = np.asarray(xy, np.float64)
    return xy @ T[:2, :2].T + T[:2, 2]


def align(src, dst, init=(0.0, 0.0, 0.0), iters=40):
    """(T, inlier share, residual): the 2D motion taking src onto dst.

    Iterative closest point with a gate that narrows from 2 m to 0.3 m, so the
    things that really moved (other cars) drop out of the fit.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(dst)
    T = rigid(*init)
    share = resid = 0.0
    for it in range(iters):
        moved = apply(T, src)
        d, j = tree.query(moved)
        gate = max(0.3, 2.0 * (1.0 - it / float(iters)))
        ok = d < gate
        if ok.sum() < 30:
            break
        A, B = src[ok], dst[j[ok]]
        ca, cb = A.mean(axis=0), B.mean(axis=0)
        H = (A - ca).T @ (B - cb)
        yaw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        R = rigid(yaw, 0.0, 0.0)[:2, :2]
        t = cb - R @ ca
        T = rigid(yaw, t[0], t[1])
        share, resid = float(ok.mean()), float(np.sqrt(np.mean(d[ok] ** 2)))
    return T, share, resid


def coarse_shift(src, dst, cell=0.25, half=40.0):
    """A first guess of the shift taking src onto dst, by phase correlation of
    two occupancy grids. Pure. Good to a cell, and blind to rotation."""
    def grid(p):
        n = int(2 * half / cell)
        g = np.zeros((n, n))
        inside = (np.abs(p[:, 0]) < half) & (np.abs(p[:, 1]) < half)
        q = ((p[inside] + half) / cell).astype(int).clip(0, n - 1)
        g[q[:, 1], q[:, 0]] = 1.0
        return g
    F = np.fft.fft2(grid(dst)) * np.conj(np.fft.fft2(grid(src)))
    F /= np.abs(F) + 1e-9
    c = np.real(np.fft.ifft2(F))
    iy, ix = np.unravel_index(int(c.argmax()), c.shape)
    n = c.shape[0]
    return ((ix if ix < n // 2 else ix - n) * cell, (iy if iy < n // 2 else iy - n) * cell)


def motion(T):
    """(yaw, tx, ty) of a 3x3 rigid matrix. Pure."""
    return (math.atan2(T[1, 0], T[0, 0]), T[0, 2], T[1, 2])


def sequence_poses(clouds):
    """For each sweep, the matrix taking its coordinates into the first sweep's,
    and how well each step fitted: (poses, [(inlier share, residual)]).

    Each step is aligned forward, starting from the step before it (and from
    a phase-correlation guess), then once more backward, starting from the
    step after it; a backward try is kept when it matches clearly more
    points. The backward pass is for the start of a sequence, where the
    forward pass has no motion to start from: on a road lined with walls and
    curbs that run along the way the car goes, an alignment started from
    standing still slides along them. MEASURED on job 2852, 2026-11-25: the
    first step of sequence G08-M4-B came out at 0.85 m with 12% of points
    matched where the car, speeding up from 5 to 10 m/s, had covered about
    2.6 m; started from the next step's motion it matches 53%, at 2.59 m, and
    the overlay shows the curbs of both sweeps on top of each other.
    """
    structs = [structure(c) for c in clouds]
    steps, fits = [], []
    last = (0.0, 0.0, 0.0)
    for k in range(1, len(structs)):
        cur, prev = structs[k], structs[k - 1]
        best = None
        for guess in (last, (0.0,) + coarse_shift(cur, prev)):
            T, share, resid = align(cur, prev, init=guess)
            if best is None or share > best[1] + 0.02 or (abs(share - best[1]) <= 0.02
                                                          and resid < best[2]):
                best = (T, share, resid)
        T, share, resid = best
        last = motion(T)
        steps.append(T)
        fits.append((share, resid))
    for k in range(len(steps) - 2, -1, -1):
        T, share, resid = align(structs[k + 1], structs[k], init=motion(steps[k + 1]))
        if share > fits[k][0] + 0.02:
            steps[k], fits[k] = T, (share, resid)
    poses = [np.eye(3)]
    for T in steps:
        poses.append(poses[-1] @ T)
    return poses, [(1.0, 0.0)] + fits


# --------------------------------------------------------------------------
# linking boxes
# --------------------------------------------------------------------------

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def gate(t, group, k):
    """How far from its prediction a track will take a box at frame k. Pure.

    GATE once the track's speed is known from two of its boxes, FIRST_GATE
    before that; never less than half the object's length, because the
    centre of a long vehicle shifts as different parts of it come into view
    (measured: a parked 12.6 m container trailer broke into two tracks).
    """
    k0, box0, _, _ = t["items"][-1]
    base = GATE[group] if len(t["items"]) >= 2 else FIRST_GATE[group]
    return max(base, 0.5 * box0["size"][0]) * max(1, k - k0) ** 0.5


def footprint_iou(a, b):
    """Bird's-eye IoU of two boxes as lidar3d.detect returns them. Shapely
    does the overlap."""
    from shapely.geometry import Polygon

    def poly(box):
        (cx, cy), (l, w) = box["centre"][:2], box["size"][:2]
        c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
        return Polygon([(cx + c * dx - s * dy, cy + s * dx + c * dy)
                        for dx, dy in ((l / 2, w / 2), (-l / 2, w / 2),
                                       (-l / 2, -w / 2), (l / 2, -w / 2))])
    p, q = poly(a), poly(b)
    inter = p.intersection(q).area
    union = p.area + q.area - inter
    return inter / union if union > 0 else 0.0


def one_box_per_object(boxes, iou=SAME_OBJECT_IOU):
    """The boxes of one sweep with same-object duplicates removed: highest
    score first, a box is dropped when it overlaps a kept box of the same GROUP
    by more than `iou`. Boxes outside GROUPS pass through. Order is kept."""
    order = sorted(range(len(boxes)), key=lambda i: -boxes[i]["score"])
    kept = []
    for i in order:
        group = GROUPS.get(boxes[i]["label"])
        if group is not None and any(GROUPS.get(boxes[j]["label"]) == group
                                     and footprint_iou(boxes[i], boxes[j]) > iou
                                     for j in kept):
            continue
        kept.append(i)
    return [boxes[i] for i in sorted(kept)]


def link(frames, poses, start=0.3, floor=0.15, max_gap=MAX_GAP):
    """Tracks from per-frame boxes, as lists of (frame position, box) in order.

    frames is a list (one entry per sweep, in order) of box lists as
    lidar3d.detect returns them; poses from sequence_poses. A track starts
    from a box scoring `start` or more and is continued by boxes down to
    `floor`; it ends after `max_gap` frames with no box. Each frame's boxes
    and live tracks are paired closest first, each within the track's gate()
    of where it was predicted to be, and only within a GROUP. A track's speed
    comes from its own last two boxes, never from the detector. Boxes of
    classes outside GROUPS are ignored, and a sweep's same-object duplicates
    are removed first (one_box_per_object).
    """
    tracks = []        # each: {"group", "items": [(k, box, (x, y) world, yaw world)], "last": k}
    for k, boxes in enumerate(frames):
        T = poses[k]
        theta = math.atan2(T[1, 0], T[0, 0])
        for t in tracks:
            if k - t["last"] > max_gap:
                t["done"] = True
        live = [t for t in tracks if not t.get("done")]
        cand = []
        here = []
        for box in one_box_per_object([b for b in boxes if b["score"] >= floor]):
            group = GROUPS.get(box["label"])
            if group is None:
                continue
            here.append((box, group, apply(T, box["centre"][:2])))
        pairs = []
        for i, (box, group, w) in enumerate(here):
            for j, t in enumerate(live):
                if t["group"] != group:
                    continue
                k0, _, p0, _ = t["items"][-1]
                d = float(np.hypot(*(w - (p0 + t["velocity"] * FRAME_DT * (k - k0)))))
                g = gate(t, group, k)
                if d <= g:
                    pairs.append((d / g, i, j))
        taken_box, taken_track = set(), set()
        for _, i, j in sorted(pairs):
            if i in taken_box or j in taken_track:
                continue
            taken_box.add(i)
            taken_track.add(j)
            cand.append((i, live[j]))
        for i, (box, group, w) in enumerate(here):
            if i not in taken_box and box["score"] >= start:
                t = {"group": group, "items": [], "last": k, "velocity": np.zeros(2)}
                tracks.append(t)
                cand.append((i, t))
        for i, t in cand:
            box, group, w = here[i]
            if t["items"]:
                k0, _, p0, _ = t["items"][-1]
                t["velocity"] = (w - p0) / (FRAME_DT * (k - k0))
            t["items"].append((k, box, w, wrap(box["yaw"] + theta)))
            t["last"] = k
    return [t for t in tracks if t["items"]]


def track_class(items):
    """The class a track gets: the one with the largest summed score. Pure."""
    total = {}
    for _, box, _, _ in items:
        total[box["label"]] = total.get(box["label"], 0.0) + box["score"]
    return max(sorted(total), key=lambda c: total[c])


def locked_size(items):
    """One (length, width, height) for the whole track: the score-weighted
    median of each side over its boxes. Pure."""
    sizes = np.array([box["size"] for _, box, _, _ in items], np.float64)
    weights = np.array([box["score"] for _, box, _, _ in items], np.float64)
    out = []
    for j in range(3):
        order = np.argsort(sizes[:, j])
        cum = np.cumsum(weights[order])
        out.append(float(sizes[order[np.searchsorted(cum, cum[-1] / 2.0)], j]))
    return tuple(out)


def moving(items, still=1.0):
    """Does this track really move? Pure.

    It has to cover at least 3 m, and more than 0.6 of its own length, at
    `still` m/s or more. The length matters: the centre of a parked 12 m
    trailer wanders by metres as different parts of it come into view, and
    reading that as motion pointed its box across the street (measured on
    job 2801, 2026-11-23).
    """
    if len(items) < 2:
        return False
    k0, b0, w0, _ = items[0]
    k1, _, w1, _ = items[-1]
    span = float(np.hypot(*(np.asarray(w1) - np.asarray(w0))))
    return (span >= max(3.0, 0.6 * b0["size"][0])
            and span / (FRAME_DT * max(k1 - k0, 1)) >= still)


def heading(items, still=1.0):
    """The world yaw at each item's frame. Pure.

    The detector's yaw gives the axis. A track that stands still gets one yaw
    for all its frames: the score-weighted mean axis, pointed the way most of
    its boxes point, so a 180-degree flip in one sweep cannot swing it. A
    track that moves keeps each frame's detector yaw, turned round where it
    points against the way the track is going, and smoothed over its
    neighbours; the path never replaces the axis, so jitter in the centre
    cannot turn a box sideways.
    """
    ks = np.array([k for k, _, _, _ in items], np.float64)
    xy = np.array([w for _, _, w, _ in items], np.float64)
    yaws = np.array([y for _, _, _, y in items], np.float64)
    scores = np.array([box["score"] for _, box, _, _ in items], np.float64)
    if not moving(items, still):
        axis = 0.5 * math.atan2(np.sum(scores * np.sin(2 * yaws)), np.sum(scores * np.cos(2 * yaws)))
        votes = np.sum(scores * np.cos(yaws - axis))
        one = axis if votes >= 0 else wrap(axis + math.pi)
        return [one] * len(items)
    pointed = []
    for i in range(len(items)):
        a, b = max(0, i - 1), min(len(items) - 1, i + 1)
        step = xy[b] - xy[a]
        y = yaws[i]
        if np.hypot(*step) > 0.1 and math.cos(y - math.atan2(step[1], step[0])) < 0:
            y = wrap(y + math.pi)
        pointed.append(y)
    out = []
    for i in range(len(pointed)):
        near = pointed[max(0, i - 1):i + 2]
        out.append(math.atan2(sum(math.sin(y) for y in near), sum(math.cos(y) for y in near)))
    return out


def long_side_first(size, yaws):
    """A barrier's size and yaws with its long side as the length. Pure.

    The detector learned nuScenes' barriers, whose boxes face across the
    barrier (0.2 m long, 2.4 m wide). The course's guideline takes a
    barrier's heading along its long side, so the two sides swap and the yaw
    turns a quarter.
    """
    if size[1] <= size[0]:
        return size, yaws
    return (size[1], size[0], size[2]), [wrap(y + math.pi / 2) for y in yaws]


def bottom(box):
    """The height of a detector box's underside, in its sweep's frame. Pure."""
    return box["centre"][2] - box["size"][2] / 2.0


def track_boxes(t, poses):
    """Per frame from the track's first to its last box: (frame position,
    centre x, y, z, size, yaw, interpolated?) in that frame's own sensor
    coordinates. Gaps are filled by straight-line motion in the world frame.

    Each box keeps the underside its detector box had and takes the track's
    locked height from there, so it stands on the road (the guideline: the
    bottom touches the road surface). Keeping the detector's centre instead
    floats or sinks a box whenever that sweep's box was a different height.
    MEASURED on job 2801: the detector's height varied by up to 2.8 m within
    a track, on the sweeps where a car was boxed as a truck, and one such
    box would have been written 1.1 m above the road."""
    items = t["items"]
    size = locked_size(items)
    yaws = heading(items)
    if t["group"] == "barrier":
        size, yaws = long_side_first(size, yaws)
    by_k = {k: (w, y, box) for (k, box, w, _), y in zip(items, yaws)}
    ks = sorted(by_k)
    out = []
    for k in range(ks[0], ks[-1] + 1):
        if k in by_k:
            w, yaw, box = by_k[k]
            z = bottom(box) + size[2] / 2.0
            made = False
        else:
            a = max(x for x in ks if x < k)
            b = min(x for x in ks if x > k)
            f = (k - a) / float(b - a)
            w = by_k[a][0] + f * (by_k[b][0] - by_k[a][0])
            yaw = by_k[a][1] + f * wrap(by_k[b][1] - by_k[a][1])
            z = bottom(by_k[a][2]) + f * (bottom(by_k[b][2]) - bottom(by_k[a][2])) + size[2] / 2.0
            made = True
        T = poses[k]
        inv = np.linalg.inv(T)
        x, y = apply(inv, w)
        theta = math.atan2(T[1, 0], T[0, 0])
        out.append((k, float(x), float(y), float(z), size, wrap(yaw - theta), made))
    return out


# --------------------------------------------------------------------------
# which tracks go out, and where each one stops
# --------------------------------------------------------------------------

# The guideline's eight labels for the detector's classes. Both of the
# detector's two-wheelers are Two_wheels; traffic_cone has no label.
LABELS = {"car": "Car", "truck": "Truck", "bus": "Bus", "trailer": "Trailer",
          "construction_vehicle": "Construction_vehicle", "pedestrian": "Pedestrian",
          "motorcycle": "Two_wheels", "bicycle": "Two_wheels", "barrier": "Barrier"}
# How far out each group is annotated, from the sensor, in metres: the
# guideline's vehicles to 50 m, vulnerable road users to 40 m, barriers to 30 m.
RANGE = {"vehicle": 50.0, "two_wheels": 40.0, "pedestrian": 40.0, "barrier": 30.0}
# The best box score a track needs to be written, per group; None leaves the
# group out. These are for the single-sweep fine-tuned weights (lidar3d.WEIGHTS_FT,
# the default since 2026-12-01, and WEIGHTS_FT_PREV before it): the published
# floors below raised by 0.10, chosen by correction cost on the calibration half
# of nuScenes val (75 scenes; for both sets of weights the cost rose on both
# sides of +0.10) and checked on the other 75. Against the published weights at
# their floors: cost -8.4%, phantom boxes -38%, missed objects +2.3% for the
# default (-6.8%, -33%, +3.5% for the earlier one;
# cuboid3d_eval/training/N1-01A_results.md).
MIN_SCORE = {"vehicle": 0.60, "barrier": 0.55, "pedestrian": 0.65, "two_wheels": None}
# The floors for the published weights (lidar3d.WEIGHTS), used when those load.
# MEASURED on job 2801, 2026-11-23, by judging 94 tracks by eye on the LiDAR and
# the six camera pictures. Of the tracks this keeps: vehicles 20 real of 28
# judged (83% of the 24 that could be called), barriers 19 of 21, pedestrians
# 3 of 5 (the other 2 could not be called). Two_wheels is off because 0 of the
# 10 judged at any score were two-wheelers: survey tripods, poles, a car's rear,
# a parked Jeep. A lower score is not the cure for what this misses: the long
# low-scoring vehicle and pedestrian tracks of the unbiased sample were 5 wrong
# and 1 unclear.
MIN_SCORE_PUBLISHED = {"vehicle": 0.50, "barrier": 0.45, "pedestrian": 0.55, "two_wheels": None}


def floors_for(weights_sha256):
    """The score floors made for the weights that loaded: MIN_SCORE_PUBLISHED
    for the published checkpoint, MIN_SCORE for anything else (the fine-tuned
    default). Pure."""
    import lidar3d
    return dict(MIN_SCORE_PUBLISHED if weights_sha256 == lidar3d.WEIGHTS_SHA256 else MIN_SCORE)
# A vehicle track needs this many boxes unless it starts on its scene's first
# frame or ends on its last, where a real one can be cut short. MEASURED on the
# same judgments: the six mid-scene vehicle tracks with 2 boxes held no real
# vehicle (3 unclear, 2 probably wrong, 1 wrong), and every short vehicle track
# judged real touched a scene edge. Barriers are not held to it: of their two
# mid-scene short tracks judged, one was real and one wrong.
MIN_BOXES = 3


# The second opinion a written track needs: a box of its group from
# pointpillars.py within 2 m of one of its detected boxes, scoring this much.
# None asks nothing. MEASURED on job 2801 (2026-11-25) against the 92 tracks
# judged by eye: of the 111 tracks the score floors above keep, these floors
# drop 5, all of them judged: 4 wrong (two construction vehicles that were
# not there, a signboard and a sign called barriers) and 1 real barrier seen
# on one frame only. Every judged real vehicle and pedestrian is confirmed.
# The floors were read off the same job, so that is the evidence and all of
# it. What both models get wrong together (a "car" in the trees) stays.
CONFIRM = {"vehicle": 0.3, "barrier": 0.2, "pedestrian": None, "two_wheels": None}
CONFIRM_RADIUS = 2.0


def second_opinion(boxes, judge_frames, group, radius=CONFIRM_RADIUS):
    """The best score the judge gave a box of this group within `radius` of
    any of the track's detected boxes, frame by frame; 0.0 if none. Pure.
    boxes are track_boxes() rows; judge_frames the judge's box lists, indexed
    by the same frame positions."""
    best = 0.0
    for k, x, y, _, _, _, made in boxes:
        if made:
            continue
        for d in judge_frames[k]:
            if (GROUPS.get(d["label"]) == group and d["score"] > best
                    and math.hypot(d["centre"][0] - x, d["centre"][1] - y) < radius):
                best = d["score"]
    return best


def describe(t, poses):
    """What choosing and writing a linked track needs to know about it."""
    items = t["items"]
    return {"class": track_class(items), "group": t["group"],
            "max": max(box["score"] for _, box, _, _ in items), "n": len(items),
            "first": items[0][0], "last": items[-1][0], "boxes": track_boxes(t, poses)}


def nearest(boxes):
    """How close a track's detected (not gap-filled) boxes came to the sensor,
    in metres. Pure."""
    return min(math.hypot(b[1], b[2]) for b in boxes if not b[6])


def left_out(info, n_frames, min_score=None, min_boxes=MIN_BOXES):
    """Why a track is not written, or None to write it. Pure.

    info is describe()'s dict and n_frames the length of its scene. The
    reasons are short words so a run can count them: "off" (its group is not
    pre-annotated), "score", "range" (never within its group's range) and
    "short" (a vehicle with too few boxes in the middle of its scene).
    """
    floors = MIN_SCORE if min_score is None else min_score
    group = info["group"]
    floor = floors.get(group)
    if floor is None:
        return "off"
    if info["max"] < floor:
        return "score"
    if nearest(info["boxes"]) > RANGE[group]:
        return "range"
    if (group == "vehicle" and info["n"] < min_boxes and info["first"] > 0
            and info["last"] < n_frames - 1):
        return "short"
    return None


def in_range_runs(boxes, limit):
    """The stretches of a track to write, cut where it is past `limit`. Pure.

    The guideline ends a track when its object leaves the range and gives it a
    new track if it comes back, never reusing an id, so each stretch becomes a
    track of its own. A stretch of gap-filled boxes alone holds no detection
    and is dropped.
    """
    runs, cur = [], []
    for b in boxes:
        if math.hypot(b[1], b[2]) <= limit:
            cur.append(b)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return [r for r in runs if any(not b[6] for b in r)]


def scene_key(name):
    """The sequence a frame belongs to, read from its file name. Pure.

    'week3-cuboid3d/G07/pointcloud/G07-M1-A-000001.pcd' -> 'G07-M1-A', the
    course's naming (job 2801). A name without a dash belongs to its folder.
    """
    path = str(name).replace("\\", "/")
    stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    if "-" in stem:
        return stem.rsplit("-", 1)[0]
    return path.rsplit("/", 1)[0] if "/" in path else ""


def scenes(frames):
    """The frames cut into sequences: runs of consecutive frames whose names
    share a scene_key, as [(key, [frame, ...])]. Pure. The recording car's
    motion is estimated within a sequence, never across two."""
    out = []
    for f in sorted(frames, key=lambda f: f["index"]):
        key = scene_key(f["name"])
        if out and out[-1][0] == key and f["index"] == out[-1][1][-1]["index"] + 1:
            out[-1][1].append(f)
        else:
            out.append((key, [f]))
    return out
