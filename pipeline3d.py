"""The steps lidar3d's --lidar-bevfusion (off by default) adds to the tool's own,
as pure functions on numpy and track3d. annotate.adapter_lidar3d calls them at
fixed points of its own order; without the flag none of them runs.

In the adapter's order:

  1. fuse_sequence, before linking. Each sweep's BEVFusion boxes and the second
     model's (PointPillars) boxes become one list (fuse_sweep): two boxes of one
     group, one from each model, whose footprints overlap by more than
     FUSION_IOU (bird's-eye IoU, track3d.footprint_iou) become one box. Centre,
     size and velocity are weighted by model weight x score, the yaw by the same
     weights once a box pointing the other way is turned round, the label is the
     heavier box's, and the score is (s_det + w s_pp) / (1 + w) with w =
     PP_WEIGHT. A box only one model found keeps its geometry and 1 / (1 + w)
     of its score (BEVFusion) or w / (1 + w) (PointPillars). Two boxes of one
     model never fuse: track3d.one_box_per_object still settles those.
  2. link: track3d.link with a track started from a box scoring LINK_START and
     continued down to LINK_FLOOR (the fused scores of step 1).
  3. describe, for each linked track: track_boxes takes the track's one size
     from its TOP_K highest-scoring boxes (the tool's own statistic over those
     boxes only), then anchor_rows keeps, on every detected frame, the corner
     nearest the sensor where the detector box had it while the box takes that
     size; a gap-filled frame takes the move interpolated in the world frame.
  4. FLOORS in place of track3d.MIN_SCORE for track3d.left_out, then
     short_low_score: a track with fewer than SHORT_BOXES boxes whose best score
     is under its group's floor plus SHORT_MARGIN is not written.
  5. confirm_rows, for the second opinion: track3d.second_opinion looks only at
     the frames where the track holds a box BEVFusion found, alone or fused, so
     a box PointPillars found alone cannot confirm itself.
  6. static_runs, after track3d.in_range_runs: a track that does not move
     (track3d.moving) and whose detected centres all lie within STATIC_RADIUS of
     their score-weighted median is written at that median on every frame;
     height, size and yaw stay as step 3 made them.
  7. range_guard: the tool's own range rule applied once more to the rows
     finally written, since step 6 moves boxes after the range cut. A row past
     the range is dropped, a stretch cut in two becomes two tracks, and a
     stretch left with no detected box is not written.
  8. close_sparse, in place of cvatkit.close_track: each stretch is written as
     the fewest of its own boxes from which CVAT's interpolation (centre and
     size linear, yaw the short way round, the last keyframe held until the
     outside shape) gives back every box within KEYFRAME_TOLERANCE, half the
     edit tolerance. The first frame is always a keyframe.

Every number here was chosen on the calibration half of nuScenes val (75
scenes) and the other 75 were scored afterwards; README, "lidar3d",
--lidar-bevfusion, gives the result and its caveats.
"""
import math

import numpy as np

import track3d

# Step 1: the fusion.
FUSION_IOU = 0.5                    # a pair fuses when its footprints overlap by more than this
DET_WEIGHT = 1.0                    # the main detector's (BEVFusion's) model weight
PP_WEIGHT = 0.5                     # PointPillars' model weight
DETECTOR, POINTPILLARS = 0, 1
# Step 2: the linker's start and continue scores (track3d.link's defaults are 0.3 and 0.15).
LINK_START = 0.15
LINK_FLOOR = 0.12
# Step 3: a track's one size comes from this many of its highest-scoring boxes.
TOP_K = 3
# Step 4: the best box score a track needs, per group (None would leave a group out).
FLOORS = {"vehicle": 0.55, "barrier": 0.40, "pedestrian": 0.45, "two_wheels": 0.45}
# ... and fewer boxes than this with a best score under the group's floor plus the margin.
SHORT_BOXES = 5
SHORT_MARGIN = 0.20
SHORT_REASON = "short_low_score"    # the reason the adapter counts such a track under
# Step 6: a track standing still within this many metres of its median centre.
STATIC_RADIUS = 0.5
# Step 8: half the edit tolerance (centre 0.3 m, sides 0.2 m, yaw 10 degrees modulo 180),
# and the same bound on the centre's height, so a box keeps standing where step 3 stood it.
EDIT_TOLERANCE = {"centre": 0.3, "z": 0.3, "side": 0.2, "yaw": math.radians(10.0)}
KEYFRAME_SCALE = 0.5
KEYFRAME_TOLERANCE = {k: KEYFRAME_SCALE * v for k, v in EDIT_TOLERANCE.items()}
MAX_ARRAY_BYTES = 64 << 20          # the keyframe search works on this much at a time
INF = 1 << 40
EPS = 1e-9


# --------------------------------------------------------------------------
# step 1: the fusion
# --------------------------------------------------------------------------

def align_yaw(yaw, ref):
    """yaw, turned by pi when it points more than 90 degrees away from ref. Pure."""
    return yaw if math.cos(yaw - ref) >= 0.0 else track3d.wrap(yaw + math.pi)


def fused_box(members, weights):
    """One box from a cluster: members [(model, box)], at most one per model;
    weights (detector, PointPillars). The module docstring gives the rule. Pure."""
    omega = [weights[m] * b["score"] for m, b in members]
    score = sum(omega) / sum(weights)
    live = [(b, w) for (_, b), w in zip(members, omega) if w > 0.0]
    if len(live) <= 1:                  # nothing to average: the box itself, its score rescaled
        box = live[0][0] if live else members[0][1]
        return dict(box, score=score)
    ref = max(live, key=lambda bw: bw[1])[0]     # the first of equal weights: the detector's
    total = sum(w for _, w in live)
    centre = tuple(sum(w * b["centre"][k] for b, w in live) / total for k in range(3))
    size = tuple(sum(w * b["size"][k] for b, w in live) / total for k in range(3))
    velocity = tuple(sum(w * b["velocity"][k] for b, w in live) / total for k in range(2))
    yaws = [(align_yaw(b["yaw"], ref["yaw"]), w) for b, w in live]
    yaw = math.atan2(sum(w * math.sin(y) for y, w in yaws), sum(w * math.cos(y) for y, w in yaws))
    return {"label": ref["label"], "score": score, "centre": centre, "size": size, "yaw": yaw,
            "velocity": velocity}


def fuse_sweep(det, pp, iou=FUSION_IOU, pp_weight=PP_WEIGHT, score_floor=None, overlap=None,
               stats=None):
    """One sweep's detector boxes `det` fused with its PointPillars boxes `pp`
    (box dicts as lidar3d.detect and pointpillars.detect return them). Returns
    (boxes, backed): the fused boxes, best first, only those scoring above
    score_floor when one is given (compared in float32, as the detectors
    compare), and for each one whether it holds a detector box. Pure apart from
    `stats`, a dict that gets the sweep's counts.

    In order of model weight x score, highest first (ties: the detector, then
    each model's own order), a box joins the open cluster of the other model's
    box of its group that it overlaps most, when that overlap is above `iou`,
    and opens a cluster of its own otherwise. Boxes outside track3d.GROUPS: the
    detector's pass unchanged, PointPillars' are left out. The list comes back
    sorted by score, stably: clusters holding a detector box in the detector's
    order, then PointPillars-only clusters in PointPillars' order."""
    if not 0.0 <= iou < 1.0:
        raise ValueError("fusion IoU %r: give a number from 0 up to 1" % (iou,))
    if not pp_weight >= 0.0:
        raise ValueError("PointPillars weight %r: give a number of 0 or more" % (pp_weight,))
    overlap = track3d.footprint_iou if overlap is None else overlap
    groups = track3d.GROUPS
    models = (det, pp)
    weights = (DET_WEIGHT, float(pp_weight))
    names = sorted(set(groups.values()))
    group = [np.array([names.index(groups[b["label"]]) if b["label"] in groups else -1
                       for b in boxes], np.int64) for boxes in models]
    xy = [np.array([b["centre"][:2] for b in boxes], np.float64).reshape(-1, 2) for boxes in models]
    # half the footprint's diagonal: two footprints whose centres are further apart
    # than the sum of theirs cannot overlap, so their IoU is not computed
    reach = [np.array([0.5 * math.hypot(b["size"][0], b["size"][1]) for b in boxes], np.float64)
             for boxes in models]
    entries = [(m, i) for m in (DETECTOR, POINTPILLARS) for i in range(len(models[m]))
               if group[m][i] >= 0]
    entries.sort(key=lambda e: (-weights[e[0]] * models[e[0]][e[1]]["score"], e[0], e[1]))
    is_open = [np.zeros(len(boxes), bool) for boxes in models]
    opened = [np.zeros(len(boxes), np.int64) for boxes in models]       # order of opening, for ties
    partner = [[None] * len(boxes) for boxes in models]
    for rank, (m, i) in enumerate(entries):
        o = 1 - m
        near = np.nonzero(is_open[o] & (group[o] == group[m][i])
                          & (np.hypot(xy[o][:, 0] - xy[m][i, 0], xy[o][:, 1] - xy[m][i, 1])
                             <= reach[o] + reach[m][i]))[0]
        best, best_iou = None, iou
        for j in sorted(near.tolist(), key=lambda j: opened[o][j]):
            v = overlap(models[m][i], models[o][j])
            if v > best_iou:
                best, best_iou = j, v
        if best is None:
            is_open[m][i] = True
            opened[m][i] = rank
        else:
            is_open[o][best] = False
            partner[o][best], partner[m][i] = i, best
    out, backed = [], []
    n_fused = 0
    for i, b in enumerate(det):
        if group[0][i] < 0:
            out.append(dict(b))
        elif partner[0][i] is None:
            out.append(fused_box([(DETECTOR, b)], weights))
        else:
            out.append(fused_box([(DETECTOR, b), (POINTPILLARS, pp[partner[0][i]])], weights))
            n_fused += 1
        backed.append(True)
    for j, b in enumerate(pp):
        if group[1][j] >= 0 and partner[1][j] is None:
            out.append(fused_box([(POINTPILLARS, b)], weights))
            backed.append(False)
    order = sorted(range(len(out)), key=lambda k: -out[k]["score"])
    if score_floor is not None:
        floor = np.float32(score_floor)
        order = [k for k in order if np.float32(out[k]["score"]) > floor]
    if stats is not None:
        stats["fused_pairs"] = stats.get("fused_pairs", 0) + n_fused
        stats["sweeps"] = stats.get("sweeps", 0) + 1
    return [out[k] for k in order], [backed[k] for k in order]


def fuse_sequence(det_sweeps, pp_sweeps, score_floor=None, stats=None):
    """fuse_sweep on each sweep of a sequence. Returns (sweeps, backing): the
    fused box lists, one per sweep, and {id(box): (box, holds a detector box)}
    for every box returned, which confirm_rows reads once the boxes are linked.
    The ids hold while `sweeps` lives."""
    if len(det_sweeps) != len(pp_sweeps):
        raise ValueError("%d detector sweeps against %d PointPillars sweeps"
                         % (len(det_sweeps), len(pp_sweeps)))
    sweeps, backing = [], {}
    for det, pp in zip(det_sweeps, pp_sweeps):
        boxes, backed = fuse_sweep(det, pp, score_floor=score_floor, stats=stats)
        sweeps.append(boxes)
        for b, f in zip(boxes, backed):
            backing[id(b)] = (b, f)
    return sweeps, backing


# --------------------------------------------------------------------------
# step 2: linking
# --------------------------------------------------------------------------

def link(found, poses):
    """track3d.link with this pipeline's start and continue scores."""
    return track3d.link(found, poses, start=LINK_START, floor=LINK_FLOOR)


# --------------------------------------------------------------------------
# step 3: the size and the nearest corner
# --------------------------------------------------------------------------

def top_k_items(items, k=TOP_K):
    """The k highest-scoring of a track's items, in frame order; ties go to the
    earlier item. k None, or at least the item count, keeps them all. Pure."""
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
        raise ValueError("top-k needs a whole number k >= 1, not %r" % (k,))
    if k is None or k >= len(items):
        return list(items)
    best = sorted(range(len(items)), key=lambda i: (-items[i][1]["score"], i))[:k]
    return [items[i] for i in sorted(best)]


def track_boxes(t, poses, top_k=TOP_K):
    """track3d.track_boxes with the track's one size taken from its top_k
    highest-scoring boxes. With top_k None it is track3d.track_boxes exactly,
    which a test holds it to. Pure."""
    items = t["items"]
    size = track3d.locked_size(top_k_items(items, top_k))
    yaws = track3d.heading(items)
    if t["group"] == "barrier":
        size, yaws = track3d.long_side_first(size, yaws)
    by_k = {k: (w, y, box) for (k, box, w, _), y in zip(items, yaws)}
    ks = sorted(by_k)
    out = []
    for k in range(ks[0], ks[-1] + 1):
        if k in by_k:
            w, yaw, box = by_k[k]
            z = track3d.bottom(box) + size[2] / 2.0
            made = False
        else:
            a = max(x for x in ks if x < k)
            b = min(x for x in ks if x > k)
            f = (k - a) / float(b - a)
            w = by_k[a][0] + f * (by_k[b][0] - by_k[a][0])
            yaw = by_k[a][1] + f * track3d.wrap(by_k[b][1] - by_k[a][1])
            z = (track3d.bottom(by_k[a][2]) + f * (track3d.bottom(by_k[b][2])
                                                   - track3d.bottom(by_k[a][2])) + size[2] / 2.0)
            made = True
        T = poses[k]
        inv = np.linalg.inv(T)
        x, y = track3d.apply(inv, w)
        theta = math.atan2(T[1, 0], T[0, 0])
        out.append((k, float(x), float(y), float(z), size, track3d.wrap(yaw - theta), made))
    return out


def corner_shift(centre, yaw, size, det_size, det_yaw):
    """How far a written box's centre moves, in its sweep's frame, so that the
    corner nearest the sensor stays where the detected box has it while the box
    takes `size`. centre (x, y), yaw and size are the written box's; det_size
    and det_yaw the detected box's (its centre is the written centre). The
    detected box is read in the written box's axes, its length and width
    swapped when its yaw is nearer a quarter turn off the written yaw than in
    line with it, modulo 180 degrees (a barrier after track3d.long_side_first).
    The corner is the one in the quarter of the box the sensor (the origin) lies
    in. Pure."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = det_yaw - yaw
    if abs(math.cos(d)) >= abs(math.sin(d)):
        a_det, b_det = det_size[0] / 2.0, det_size[1] / 2.0
    else:
        a_det, b_det = det_size[1] / 2.0, det_size[0] / 2.0
    a, b = size[0] / 2.0, size[1] / 2.0
    px = -(c * centre[0] + s * centre[1])            # the sensor in the box's own axes
    py = s * centre[0] - c * centre[1]
    u = (1.0 if px >= 0.0 else -1.0) * (a_det - a)
    v = (1.0 if py >= 0.0 else -1.0) * (b_det - b)
    return (c * u - s * v, s * u + c * v)


def pose_yaw(T):
    """The yaw of a sweep's pose matrix, as track3d reads it. Pure."""
    return math.atan2(T[1, 0], T[0, 0])


def anchor_rows(rows, items, poses):
    """track_boxes rows with each detected row's centre moved by corner_shift()
    against its frame's detector box, and each gap-filled row's by the moves of
    the detected rows on either side, interpolated in the world frame. Frame,
    height, size, yaw and the gap flag stay. Pure."""
    det = {k: box for k, box, _, _ in items}
    sensor, world = {}, {}
    for k, x, y, _, size, yaw, made in rows:
        if made:
            continue
        if k not in det:
            raise ValueError("a detected row at frame %d, where the track has no box" % k)
        box = det[k]
        dx, dy = corner_shift((x, y), yaw, size, box["size"], box["yaw"])
        th = pose_yaw(poses[k])
        sensor[k] = (dx, dy)
        world[k] = (math.cos(th) * dx - math.sin(th) * dy, math.sin(th) * dx + math.cos(th) * dy)
    ks = sorted(world)
    out = []
    for k, x, y, z, size, yaw, made in rows:
        if made:
            a = max(j for j in ks if j < k)
            b = min(j for j in ks if j > k)
            f = (k - a) / float(b - a)
            wx = world[a][0] + f * (world[b][0] - world[a][0])
            wy = world[a][1] + f * (world[b][1] - world[a][1])
            th = pose_yaw(poses[k])
            dx, dy = math.cos(th) * wx + math.sin(th) * wy, -math.sin(th) * wx + math.cos(th) * wy
        else:
            dx, dy = sensor[k]
        if not (math.isfinite(dx) and math.isfinite(dy)):
            raise ValueError("the corner move at frame %d is not finite" % k)
        out.append((k, float(x + 1.0 * dx), float(y + 1.0 * dy), z, size, yaw, made))
    return out


def describe(t, poses, top_k=TOP_K, anchor=True):
    """track3d.describe with step 3's rows as "boxes". With top_k None and
    anchor False it is track3d.describe exactly, which a test holds it to."""
    items = t["items"]
    rows = track_boxes(t, poses, top_k)
    if anchor:
        rows = anchor_rows(rows, items, poses)
    return {"class": track3d.track_class(items), "group": t["group"],
            "max": max(box["score"] for _, box, _, _ in items), "n": len(items),
            "first": items[0][0], "last": items[-1][0], "boxes": rows}


# --------------------------------------------------------------------------
# step 4: short, low-scoring tracks
# --------------------------------------------------------------------------

def short_low_score(info, floors=None, n_boxes=SHORT_BOXES, above=SHORT_MARGIN):
    """True when a track has fewer than n_boxes boxes and its best score is
    under its group's floor plus `above`. info is describe()'s dict, floors
    track3d.left_out's (default FLOORS). A group without a floor is left out by
    the tool already. Pure."""
    floor = (FLOORS if floors is None else floors).get(info["group"])
    if floor is None:
        return False
    return info["n"] < n_boxes and info["max"] < round(floor + above, 6)


# --------------------------------------------------------------------------
# step 5: the second opinion
# --------------------------------------------------------------------------

def detector_frames(items, backing):
    """The frames at which a linked track's box holds a detector box. items are
    track3d.link's (frame, box, world xy, world yaw); backing is
    fuse_sequence's. Pure."""
    frames = set()
    for k, box, _, _ in items:
        entry = backing.get(id(box))
        if entry is None or entry[0] is not box:
            raise ValueError("frame %d: a linked box that the fusion did not return" % k)
        if entry[1]:
            frames.add(k)
    return frames


def confirm_rows(rows, items, backing):
    """The track's rows the second opinion may look at: those at frames where it
    holds a box the detector found, alone or fused. Gap-filled rows have no box
    and drop out too. Pure."""
    frames = detector_frames(items, backing)
    return [r for r in rows if r[0] in frames]


# --------------------------------------------------------------------------
# step 6: tracks that stand still
# --------------------------------------------------------------------------

def weighted_median(values, weights):
    """The weighted median, taken as track3d.locked_size takes each side's. Pure."""
    values = np.asarray(values, np.float64)
    order = np.argsort(values)
    cum = np.cumsum(np.asarray(weights, np.float64)[order])
    return float(values[order[np.searchsorted(cum, cum[-1] / 2.0)]])


def static_centre(items):
    """(median world centre, the largest distance of a detected box's world
    centre from it): the score-weighted median of x and of y over a linked
    track's items. Pure."""
    w = np.array([np.asarray(c, np.float64) for _, _, c, _ in items]).reshape(-1, 2)
    s = np.array([box["score"] for _, box, _, _ in items], np.float64)
    m = np.array([weighted_median(w[:, 0], s), weighted_median(w[:, 1], s)])
    return m, float(np.max(np.hypot(w[:, 0] - m[0], w[:, 1] - m[1])))


def standing_centre(items, radius=STATIC_RADIUS):
    """The world centre a track is written at when it stands still: it has two
    boxes or more, track3d.moving calls it still, and every detected centre lies
    within `radius` of the score-weighted median. None otherwise. Pure."""
    if len(items) < 2 or track3d.moving(items):
        return None
    centre, spread = static_centre(items)
    return centre if spread <= radius else None


def to_sensor(T, w):
    """A world (x, y) in the frame of the sweep with pose T, as
    track3d.track_boxes puts it there. Pure."""
    x, y = track3d.apply(np.linalg.inv(T), np.asarray(w, np.float64))
    return float(x), float(y)


def static_rows(rows, centre, poses):
    """Rows with the world centre `centre` on every frame; height, size, yaw and
    the gap flag as they were. Pure."""
    out = []
    for k, _, _, z, size, yaw, made in rows:
        nx, ny = to_sensor(poses[k], centre)
        out.append((k, nx, ny, z, size, yaw, made))
    return out


def static_runs(runs, rows, items, poses, radius=STATIC_RADIUS):
    """The stretches track3d.in_range_runs cut from `rows`, with every row moved
    to the track's standing centre when it has one (standing_centre), else
    `runs` itself. Pure."""
    centre = standing_centre(items, radius)
    if centre is None:
        return runs
    at = {r[0]: r for r in static_rows(rows, centre, poses)}
    return [[at[r[0]] for r in run] for run in runs]


# --------------------------------------------------------------------------
# step 7: the range once more
# --------------------------------------------------------------------------

def range_guard(runs, limit):
    """Each stretch cut once more by track3d.in_range_runs at the same limit: a
    row farther than `limit` from the sensor is dropped, a stretch cut in two
    becomes two, and one left with gap-filled rows only, or none, is not
    written. A stretch already within the limit comes back as the same list.
    Pure."""
    out = []
    for run in runs:
        got = track3d.in_range_runs(run, limit)
        out += [run] if len(got) == 1 and len(got[0]) == len(run) else got
    return out


# --------------------------------------------------------------------------
# step 8: keyframes
# --------------------------------------------------------------------------

def interp(a, b, t):
    """Boxes [x y z l w h yaw] between keyframe boxes a and b at fractions t, as
    CVAT draws the frames between two keyframes: centre and size linear, yaw the
    short way round. Broadcasts. Pure."""
    t = np.asarray(t, float)
    out = a + (b - a) * t[..., None]
    turn = np.mod(b[..., 6] - a[..., 6] + math.pi, 2 * math.pi) - math.pi
    out[..., 6] = a[..., 6] + turn * t
    return out


def within(ref, got, tol):
    """True where box `got` is within `tol` of box `ref` ((..., 7) arrays). Pure."""
    with np.errstate(invalid="ignore"):
        ok = np.hypot(ref[..., 0] - got[..., 0], ref[..., 1] - got[..., 1]) <= tol["centre"]
        if tol["z"] is not None:
            ok = ok & (np.abs(ref[..., 2] - got[..., 2]) <= tol["z"])
        ok = ok & (np.abs(ref[..., 3:6] - got[..., 3:6]) <= tol["side"]).all(axis=-1)
        dyaw = np.abs(np.mod(ref[..., 6] - got[..., 6] + math.pi / 2, math.pi) - math.pi / 2)
        return ok & (dyaw <= tol["yaw"])


def deviation(ref, got, tol):
    """The largest share of `tol` box `got` uses against box `ref` (1 at the
    edge). Pure."""
    parts = [np.hypot(ref[..., 0] - got[..., 0], ref[..., 1] - got[..., 1]) / tol["centre"],
             np.abs(ref[..., 3:6] - got[..., 3:6]).max(axis=-1) / tol["side"],
             np.abs(np.mod(ref[..., 6] - got[..., 6] + math.pi / 2, math.pi) - math.pi / 2) / tol["yaw"]]
    if tol["z"] is not None:
        parts.append(np.abs(ref[..., 2] - got[..., 2]) / tol["z"])
    return np.maximum.reduce(parts)


def select_keyframes(rows, tol=KEYFRAME_TOLERANCE, max_bytes=MAX_ARRAY_BYTES):
    """Indices of the fewest keyframes among a stretch's boxes (rows, (n, 7),
    one per consecutive frame) from which interpolation, and the hold after the
    last keyframe, give every box within `tol`; the first frame is always one.
    Ties: the smallest summed deviation, then the latest predecessor. Exact
    (dynamic programming). The pairs of keyframes are checked max_bytes at a
    time, so a long sequence does not need n^3 memory at once; that changes no
    number, since every value is computed on its own. Pure."""
    b = np.asarray(rows, float).reshape(-1, 7)
    n = len(b)
    if n <= 1:
        return list(range(n))
    idx = np.arange(n)
    j3, k3 = idx[None, :, None], idx[None, None, :]
    step = max(1, int(max_bytes // (n * n * 7 * 8)))
    edge = np.zeros((n, n), bool)       # (keyframe i, keyframe j): every frame between them within tol
    dev = np.zeros((n, n), float)
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        i3 = idx[i0:i1, None, None]
        inner = (i3 < k3) & (k3 < j3)
        pts = interp(b[i0:i1, None, None, :], b[None, :, None, :], (k3 - i3) / np.maximum(j3 - i3, 1))
        ref = np.broadcast_to(b[None, None, :, :], pts.shape)
        edge[i0:i1] = (within(ref, pts, tol) | ~inner).all(axis=2) & (idx[i0:i1, None] < idx[None, :])
        dev[i0:i1] = np.where(inner, deviation(ref, pts, tol), 0.0).sum(axis=2)
    later = idx[None, :] > idx[:, None]                                   # (keyframe i, frame k)
    held = np.broadcast_to(b[:, None, :], (n, n, 7))
    seen = np.broadcast_to(b[None, :, :], (n, n, 7))
    hold_ok = (within(seen, held, tol) | ~later).all(axis=1)
    hold_dev = np.where(later, deviation(seen, held, tol), 0.0).sum(axis=1)
    count, dsum, back = [INF] * n, [math.inf] * n, [-1] * n
    count[0], dsum[0] = 1, 0.0
    for j in range(1, n):
        best = None
        for i in range(j - 1, -1, -1):                  # the latest predecessor first: it keeps a tie
            if edge[i, j] and count[i] < INF:
                key = (count[i] + 1, dsum[i] + float(dev[i, j]))
                if best is None or key[0] < best[0] or (key[0] == best[0] and key[1] < best[1] - EPS):
                    best = key + (i,)
        count[j], dsum[j], back[j] = best           # j - 1 always reaches j: no frame lies between
    end = None
    for i in range(n - 1, -1, -1):
        if hold_ok[i]:
            key = (count[i], dsum[i] + float(hold_dev[i]))
            if end is None or key[0] < end[0] or (key[0] == end[0] and key[1] < end[1] - EPS):
                end = key + (i,)
    path = [end[2]]
    while back[path[-1]] >= 0:
        path.append(back[path[-1]])
    return path[::-1]


def cuboid_row(shape):
    """[x, y, z, length, width, height, yaw] of a cuboid as the adapter writes it
    (16 numbers: position, rotation about z only, scale, seven zeros). Anything
    else raises. Pure."""
    p = shape["points"]
    if len(p) != 16 or p[3] != 0.0 or p[4] != 0.0 or any(v != 0.0 for v in p[9:]):
        raise ValueError("frame %s: a cuboid as the tool writes it has 16 numbers, no x or y "
                         "rotation and seven zeros; got %r" % (shape.get("frame"), p))
    return np.array([p[0], p[1], p[2], p[6], p[7], p[8], p[5]], float)


def close_sparse(shapes, n_frames, tol=KEYFRAME_TOLERANCE):
    """In place of cvatkit.close_track for one stretch: its keyframes
    (select_keyframes), closed with an outside shape on the frame after the
    stretch's last frame, a copy of its last keyframe, which CVAT holds until
    then; none when the stretch reaches the job's last frame n_frames - 1. The
    stretch holds one cuboid per consecutive frame, none of them outside."""
    if not shapes:
        return shapes
    ordered = sorted(shapes, key=lambda s: s["frame"])
    frames = [s["frame"] for s in ordered]
    if frames != list(range(frames[0], frames[0] + len(frames))) or any(s.get("outside") for s in ordered):
        raise ValueError("a stretch to close holds one visible cuboid per consecutive frame; got "
                         "frames %s" % frames)
    keep = select_keyframes(np.array([cuboid_row(s) for s in ordered], float).reshape(-1, 7), tol)
    out = [ordered[i] for i in keep]
    if frames[-1] < n_frames - 1:
        tail = dict(out[-1])
        tail["frame"] = frames[-1] + 1
        tail["outside"] = True
        out.append(tail)
    return out
