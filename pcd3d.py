#!/usr/bin/env python3
"""Fit oriented 3D boxes to objects in a point cloud.

Built for the bin-picking case in the course deck: rigid cylindrical PVC
pipes, 30 mm outer diameter, lying in a cardboard box, to be picked by a
suction gripper. That shapes every choice here.

WHY NO NEURAL NETWORK. The published 3D detectors are trained on cars,
pedestrians and cyclists in street scenes. A PVC pipe in a box is none of
those, and the domain gap is not something a confidence threshold fixes. What
makes this problem easy instead is that the geometry is KNOWN: a cylinder of
known radius, rigid, in a scene with one dominant plane. Classical fitting
beats a mismatched model here, needs no weights, and brings no new dependency.

    python pcd3d.py --pcd scene.pcd --stats
    python pcd3d.py --pcd scene.pcd --stats --cylinder-radius 0.015

TWO SEGMENTATION MODES, and the choice is about whether parts TOUCH.

    default      remove the floor, group the rest by proximity, fit a box to
                 each group by PCA. Fast, and assumes objects are separated
                 by more than the point spacing.
    --cylinder-radius R
                 ignore proximity and fit the KNOWN shape instead: estimate a
                 normal per point, then RANSAC a cylinder of radius R, peel
                 off its points and repeat. Two pipes in contact are one
                 proximity group but two cylinders, so this is the mode for a
                 real bin, where parts lie against each other.

Neither mode is simply better; they fail differently, which is why both stay.

A NOTE ON WHAT A BOX CAN AND CANNOT SAY ABOUT A CYLINDER. A cylinder is
rotationally symmetric about its own axis, so its roll is not merely hard to
measure, it does not exist. Any roll value is as correct as any other. What
the fit can report is the AXIS and the centre, and for a suction gripper
approaching the surface those are exactly what the grasp needs. Do not read
meaning into rotation about the axis itself.
"""
import argparse
import math
import sys

import numpy as np


def read_pcd(path):
    """Read an ASCII PCD v0.7 file into an (N, 3) float array.

    Deliberately minimal: this reads the files the check harness writes and
    the ascii clouds a depth camera exports. A binary or binary_compressed
    PCD is refused loudly rather than parsed wrongly.
    """
    xyz = []
    data_started = False
    fields = None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if not data_started:
                upper = line.upper()
                if upper.startswith("FIELDS"):
                    fields = line.split()[1:]
                elif upper.startswith("DATA"):
                    bits = line.split()
                    kind = bits[1].lower() if len(bits) > 1 else "?"
                    if kind != "ascii":
                        raise SystemExit(
                            "%s is DATA %s; this reader only handles ascii. "
                            "Convert it first rather than letting it be parsed "
                            "wrongly." % (path, kind))
                    data_started = True
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            xyz.append((float(parts[0]), float(parts[1]), float(parts[2])))
    if fields and [f.lower() for f in fields[:3]] != ["x", "y", "z"]:
        raise SystemExit("%s has FIELDS %s; expected x y z first"
                         % (path, " ".join(fields)))
    if not xyz:
        raise SystemExit("%s contained no points" % path)
    return np.asarray(xyz, dtype=np.float64)


def remove_plane(pts, thresh=0.004, iters=200, seed=0):
    """Drop the dominant plane. Returns (kept, plane_normal, n_removed).

    The bin floor is usually most of the cloud, and because every object
    touches it, leaving it in means one connected blob instead of one cluster
    per object. RANSAC rather than "lowest z" because a camera is rarely
    level with the bin.
    """
    if len(pts) < 3:
        return pts, None, 0
    rng = np.random.default_rng(seed)
    best_inliers, best_normal = None, None
    for _ in range(iters):
        idx = rng.choice(len(pts), 3, replace=False)
        a, b, c = pts[idx]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n = n / norm
        inliers = np.abs((pts - a) @ n) < thresh
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers, best_normal = inliers, n
    if best_inliers is None:
        return pts, None, 0

    # Refit by least squares on the inliers. RANSAC only ever places the plane
    # through three random points, which on a 0.4 m floor leaves it slightly
    # tilted and abandons a wedge of floor at one corner. Measured before this
    # refit: stray floor points 39 mm off a cylinder's axis, turning a 30 mm
    # pipe into a 54 mm one. Finding the right plane is not the same as
    # placing it well.
    inl = pts[best_inliers]
    p0 = inl.mean(axis=0)
    _, _, vh = np.linalg.svd(inl - p0, full_matrices=False)
    n = vh[2]
    n = n / np.linalg.norm(n)

    signed = (pts - p0) @ n
    off = np.abs(signed) >= thresh
    if not off.any():
        return pts[:0], n, int(len(pts))
    # Objects sit on one side of the floor. Anything on the other side is
    # sensor noise below the surface, never a thing to pick up.
    side = 1.0 if signed[off].sum() >= 0 else -1.0
    keep = off & (signed * side > 0)
    return pts[keep], n * side, int((~keep).sum())


# A voxel hash, used as a spatial index by both cluster() and
# estimate_normals(). With the cell edge set to the search radius, every point
# within that radius of p is guaranteed to sit in one of the 27 cells around
# the cell holding p, so the search stays exact and does not grow with the
# size of the cloud.
_OFFSETS = [(dx, dy, dz)
            for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]


def _voxel_index(pts, edge):
    """Return (per-point cell keys, dict of cell -> member indices)."""
    keys = np.floor(pts / edge).astype(np.int64)
    cells = {}
    for i, k in enumerate(map(tuple, keys)):
        cells.setdefault(k, []).append(i)
    return keys, cells


def _within(pts, keys, cells, i, radius):
    """Indices of every point within `radius` of point i. Exact."""
    k = keys[i]
    cand = []
    for d in _OFFSETS:
        got = cells.get((k[0] + d[0], k[1] + d[1], k[2] + d[2]))
        if got:
            cand.extend(got)
    cand = np.asarray(cand, dtype=np.int64)
    d2 = ((pts[cand] - pts[i]) ** 2).sum(axis=1)
    return cand[d2 <= radius * radius]


def cluster(pts, eps=0.006, min_points=120):
    """Group points into connected components, as a list of index arrays.

    Two points share a component when a chain of points joins them in steps
    of at most eps. That is DBSCAN's reachability without adding
    scikit-learn, and the voxel hash above is only the index that makes it
    cheap.

    WHY THE DISTANCE TEST IS NOT OPTIONAL. The first version of this joined
    occupied CELLS and never compared the points inside them, so the real
    linking reach was anywhere from eps to 2*sqrt(3)*eps depending on where
    in its cell each point happened to fall. At the old eps=0.012 default
    that is up to 41 mm, which silently merged two pipes with a measured
    17 mm clearance into one object. eps now means what it says.

    The 6 mm default comes from the same scene: nearest-neighbour spacing is
    1.5 mm median and 2.9 mm at p90, so 6 mm keeps a surface patch joined
    while leaving a wide margin under the smallest real clearance.
    """
    if len(pts) == 0:
        return []
    keys, cells = _voxel_index(pts, eps)
    seen = np.zeros(len(pts), dtype=bool)
    out = []
    for start in range(len(pts)):
        if seen[start]:
            continue
        seen[start] = True
        stack, members = [start], []
        while stack:
            i = stack.pop()
            members.append(i)
            for j in _within(pts, keys, cells, i, eps):
                if not seen[j]:
                    seen[j] = True
                    stack.append(int(j))
        if len(members) >= min_points:
            out.append(np.asarray(members, dtype=np.int64))
    out.sort(key=len, reverse=True)
    return out


def estimate_normals(pts, radius=0.006, min_neighbours=6):
    """A surface normal per point by local PCA. Returns (normals, n_weak).

    On a cylinder's surface the least-varying local direction IS the radial
    one, which is what makes the cylinder fit below possible. Points with too
    few neighbours to define a plane get a zero normal and are reported
    rather than guessed at; a zero normal is skipped by every consumer.

    THE SIGN IS ARBITRARY. PCA gives a direction, not an orientation, so a
    normal may point into the part or out of it. Nothing here may depend on
    which, and the fit below is built so that nothing does.
    """
    normals = np.zeros_like(pts)
    if len(pts) == 0:
        return normals, 0
    keys, cells = _voxel_index(pts, radius)
    weak = 0
    for i in range(len(pts)):
        nb = _within(pts, keys, cells, i, radius)
        if len(nb) < min_neighbours:
            weak += 1
            continue
        q = pts[nb]
        _, _, vh = np.linalg.svd(q - q.mean(axis=0), full_matrices=False)
        normals[i] = vh[2]
    return normals, weak


def _basis(axis):
    """Two unit vectors spanning the plane perpendicular to axis."""
    tmp = np.array([1.0, 0.0, 0.0])
    if abs(axis[0]) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, tmp)
    u = u / np.linalg.norm(u)
    return u, np.cross(axis, u)


def _circle_meet(p, q, r):
    """Where two circles of radius r at 2-D points p and q cross: 0, 1 or 2.

    This is how the KNOWN radius buys the cylinder centre. Seen along the
    axis a cylinder is a circle of radius r, and a surface point lies on that
    circle, so the centre is exactly r away from it. Two surface points
    therefore put the centre where two circles of radius r meet. Using the
    radius this way needs no normal SIGN, which local PCA cannot supply.
    """
    d = q - p
    dist = float(np.hypot(d[0], d[1]))
    if dist < 1e-9 or dist > 2.0 * r:
        return []
    half = dist / 2.0
    h2 = r * r - half * half
    h = math.sqrt(h2) if h2 > 0.0 else 0.0
    mid = p + d * 0.5
    perp = np.array([-d[1], d[0]]) / dist
    if h == 0.0:
        return [mid]
    return [mid + perp * h, mid - perp * h]


def fit_cylinder(pts, normals, radius, thresh=0.0015, iters=300, seed=0,
                 normal_tol_deg=25.0, min_normal_angle=0.2):
    """RANSAC one cylinder of KNOWN radius. Returns (inlier mask, axis, point).

    Two surface normals are both perpendicular to the axis, so their cross
    product IS the axis direction; the known radius then fixes the centre via
    _circle_meet. That is the whole trick, and it is why this path needs
    normals while the proximity path does not.

    A point is an inlier when it sits within `thresh` of the surface AND its
    normal really does point along the radius there. The second test is what
    stops a flat patch that happens to graze the cylinder from being counted
    as pipe: a sheet crossing the surface steeply has a normal pointing the
    wrong way, and is refused even though its distance is perfect.

    WHAT IT CANNOT DO, measured rather than assumed, is reject a plane
    TANGENT to the surface. A tangent plane departs from the cylinder
    quadratically, by d*d/(2r), so for r = 15 mm and thresh = 1.5 mm a strip
    6.9 mm either side of the tangent line is inside the distance tolerance,
    and across that strip the radial direction has only turned about 25
    degrees. Tangent plane and pipe osculate, so locally there is nothing to
    separate and no choice of tolerance separates them. The arc coverage
    reported by cylinder_box is what catches that case afterwards.
    """
    empty = np.zeros(len(pts), dtype=bool)
    if len(pts) < 2:
        return empty, None, None
    usable = np.flatnonzero((normals ** 2).sum(axis=1) > 1e-12)
    if len(usable) < 2:
        return empty, None, None

    cos_tol = math.cos(math.radians(normal_tol_deg))
    rng = np.random.default_rng(seed)
    best_n, best_axis, best_point, best_mask = 0, None, None, empty
    for _ in range(iters):
        i, j = rng.choice(usable, 2, replace=False)
        axis = np.cross(normals[i], normals[j])
        length = float(np.linalg.norm(axis))
        # Near-parallel normals mean the two points sit at nearly the same
        # angle round the pipe, and their cross product is then noise rather
        # than an axis.
        if length < min_normal_angle:
            continue
        axis = axis / length
        u, v = _basis(axis)
        p2 = np.array([pts[i] @ u, pts[i] @ v])
        q2 = np.array([pts[j] @ u, pts[j] @ v])
        for c2 in _circle_meet(p2, q2, radius):
            centre = c2[0] * u + c2[1] * v
            d = pts - centre
            along = d @ axis
            rad = d - np.outer(along, axis)
            dist = np.linalg.norm(rad, axis=1)
            near = np.abs(dist - radius) < thresh
            if near.sum() <= best_n:
                continue
            safe = np.maximum(dist, 1e-12)[:, None]
            radial_ok = np.abs((rad / safe * normals).sum(axis=1)) > cos_tol
            hit = near & radial_ok
            if hit.sum() > best_n:
                best_n, best_axis, best_point, best_mask = (
                    int(hit.sum()), axis, centre, hit)
    if best_axis is None:
        return empty, None, None
    return best_mask, best_axis, best_point


def _longest_run(along, gap):
    """Mask of the longest stretch of `along` with no gap bigger than `gap`.

    A cylinder model is INFINITE, so it claims any point that happens to lie
    on the same endless tube, including a second pipe further down the same
    line. Keeping only one contiguous stretch along the axis is what turns
    that infinite surface back into one finite part.
    """
    order = np.argsort(along)
    s = along[order]
    breaks = np.flatnonzero(np.diff(s) > gap)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks + 1, [len(s)]))
    best = int(np.argmax(ends - starts))
    mask = np.zeros(len(along), dtype=bool)
    mask[order[starts[best]:ends[best]]] = True
    return mask


def _arc_covered(rad, u, v, bins=36):
    """Degrees of the circle around the axis that the points actually occupy.

    Counting occupied 10-degree bins rather than taking min-to-max, because a
    pipe scanned from one side gives two separate arcs and a range would read
    that as full coverage.
    """
    ang = np.arctan2(rad @ v, rad @ u)
    idx = ((ang + math.pi) / (2.0 * math.pi) * bins).astype(np.int64) % bins
    return 360.0 * len(np.unique(idx)) / bins


def cylinder_box(pts, axis, point, radius):
    """Centre, rotation and extents for a cylinder fit, as a box dict."""
    axis = axis / np.linalg.norm(axis)
    along = (pts - point) @ axis
    lo, hi = float(along.min()), float(along.max())
    centre = point + axis * ((lo + hi) / 2.0)
    u, v = _basis(axis)
    R = np.column_stack([axis, u, v])
    if np.linalg.det(R) < 0:
        R[:, 2] = -R[:, 2]
    d = pts - centre
    rad = d - np.outer(d @ axis, axis)
    resid = np.linalg.norm(rad, axis=1) - radius
    return {
        "centre": centre,
        "rotation": euler_from_matrix(R),
        "extents": np.array([hi - lo, 2.0 * radius, 2.0 * radius]),
        "axis": axis,
        "n_points": int(len(pts)),
        "method": "cylinder",
        # How far the points sit from the fitted surface. This reports SENSOR
        # NOISE and nothing more.
        #
        # IT DOES NOT DETECT A WRONG RADIUS, which is what an earlier version
        # of this comment claimed. Measured on the touching scene: asking for
        # 30 mm pipes where the truth is 15 mm still gives 0.0007 m, the same
        # as the correct radius, because the fit then carves the surfaces into
        # small patches and a small patch of any smooth surface lies close to
        # a larger cylinder. One of those wrong-radius fits was 88.6 degrees
        # off axis while still reporting a tidy residual.
        "radial_rms": float(np.sqrt((resid ** 2).mean())),
        # THIS is the signal that catches a wrong radius. A real pipe surface
        # wraps a wide arc around its own axis; a patch masquerading as a
        # bigger cylinder covers a narrow one. Measured arcs: 260-360 deg at
        # the correct radius, 130-190 at 8 mm, 60-120 at 30 mm, and 60-100 for
        # fits invented on a scene holding a rectangular block and no pipes.
        #
        # Reported, NOT enforced by default: a depth camera sees only the top
        # of a pipe, so genuine single-view data can legitimately sit near
        # 180 degrees or below where neighbours occlude it. Rejecting on a
        # fixed threshold would throw away real parts. Pass min_arc_deg when
        # the scan really does go all the way round.
        "arc_deg": _arc_covered(rad, u, v),
    }


def segment_cylinders(pts, radius, thresh=0.0015, iters=300, min_points=120,
                      max_objects=32, normal_radius=0.006, seed=0,
                      min_arc_deg=0.0):
    """Peel cylinders of known radius off the cloud one at a time.

    Proximity clustering asks "what is near what", which cannot separate two
    pipes in contact because they genuinely are near each other. This asks
    "what fits the shape I am looking for", which can.

    min_arc_deg is off by default. See cylinder_box for why a fixed arc
    threshold would discard real parts in single-view data.
    """
    normals, weak = estimate_normals(pts, normal_radius)
    remaining = np.arange(len(pts))
    boxes, thin = [], 0
    while len(remaining) >= min_points and len(boxes) < max_objects:
        before = len(remaining)
        sub = pts[remaining]
        mask, axis, point = fit_cylinder(
            sub, normals[remaining], radius, thresh, iters,
            seed=seed + len(boxes) + thin)
        if axis is None or mask.sum() < min_points:
            break
        # One finite part, not every point on the infinite tube.
        along = (sub[mask] - point) @ axis
        run = _longest_run(along, max(4.0 * thresh, 3.0 * normal_radius))
        chosen = np.flatnonzero(mask)[run]
        if len(chosen) < min_points:
            break
        box = cylinder_box(sub[chosen], axis, point, radius)
        if box["arc_deg"] >= min_arc_deg:
            boxes.append(box)
        else:
            thin += 1
        # The points come off either way. Leaving a rejected fit's points in
        # place would make the next pass find the same thing and loop forever.
        remaining = np.delete(remaining, chosen)
        # And termination is stated rather than assumed. Found by mutation
        # testing: deleting the line above does not make this loop WRONG, it
        # makes it INFINITE, because `boxes` stops growing at the same moment
        # `remaining` stops shrinking and neither side of the condition can
        # ever end it. A test cannot report a hang. This turns that class of
        # future mistake into an early return a test can see.
        if len(remaining) >= before:
            break
    boxes.sort(key=lambda b: b["n_points"], reverse=True)
    return boxes, {"weak_normals": weak, "unassigned": int(len(remaining)),
                   "thin_arc_rejected": thin}


def _right_handed(R):
    """Make a 3x3 basis a proper rotation. A reflection is not a pose."""
    if np.linalg.det(R) < 0:
        R = R.copy()
        R[:, 2] = -R[:, 2]
    return R


def oriented_box(pts):
    """Centre, rotation matrix and full extents of the box enclosing pts.

    Principal component analysis: the eigenvectors of the covariance are the
    object's own axes, sorted so column 0 is the longest. For an elongated
    part that first axis IS the cylinder axis, which is what a grasp needs.

    The centre returned is the centre of the extents, not the centroid of the
    points. Those differ whenever one side of the object is better sampled
    than the other, which is true of any surface scanned from one side.
    """
    c0 = pts.mean(axis=0)
    cov = np.cov((pts - c0).T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    R = _right_handed(vecs[:, order])

    local = (pts - c0) @ R
    lo, hi = local.min(axis=0), local.max(axis=0)
    extents = hi - lo
    centre = c0 + R @ ((lo + hi) / 2.0)
    return centre, R, extents


def euler_from_matrix(R):
    """(rx, ry, rz) in radians for the composition R = Rz(rz) Ry(ry) Rx(rx).

    This order is chosen for one reason: it degenerates correctly. With
    rx = ry = 0 it reduces to a pure rotation about z, which is the ONLY part
    of the convention confirmed against a real CVAT. Task 19 settled that: a
    box pushed at -45 degrees landed across a cluster built at +45, so rz is
    a positive, right-handed yaw. rx and ry are consistent with that reading
    but have NOT been seen rendered, so treat them as unverified until a 3D
    job holding a tilted object has been looked at.
    """
    sy = max(-1.0, min(1.0, float(-R[2, 0])))
    ry = math.asin(sy)
    if abs(math.cos(ry)) < 1e-7:
        # Gimbal lock: the axis points straight up or down, and rx and rz stop
        # being separable. Put the whole rotation on rz rather than returning
        # an arbitrary split between them.
        return 0.0, ry, math.atan2(-R[0, 1], R[1, 1])
    return (math.atan2(R[2, 1], R[2, 2]), ry, math.atan2(R[1, 0], R[0, 0]))


def fit_boxes(pts, plane_thresh=0.004, eps=0.006, min_points=120, seed=0,
              radius=None, normal_radius=0.006, cyl_thresh=0.0015,
              min_arc_deg=0.0):
    """The full pipeline. Returns (boxes, info), largest object first.

    Pass `radius` to fit cylinders of that known radius instead of grouping
    by proximity. See the module docstring for which mode suits what.
    """
    kept, normal, n_plane = remove_plane(pts, plane_thresh, seed=seed)
    info = {"plane_points": n_plane, "plane_normal": normal,
            "kept_points": int(len(kept))}
    if radius is not None:
        boxes, extra = segment_cylinders(
            kept, radius, thresh=cyl_thresh, min_points=min_points,
            normal_radius=normal_radius, seed=seed, min_arc_deg=min_arc_deg)
        info.update(extra)
        info["mode"] = "cylinder"
        return boxes, info

    info["mode"] = "proximity"
    out = []
    for members in cluster(kept, eps, min_points):
        cl = kept[members]
        centre, R, extents = oriented_box(cl)
        out.append({
            "centre": centre,
            "rotation": euler_from_matrix(R),
            "extents": extents,
            "axis": R[:, 0],
            "n_points": int(len(cl)),
            "method": "proximity",
            # For a cylinder the two minor extents are both the diameter and
            # should agree. How far they disagree is a cheap plausibility
            # signal: near 0 for a clean fit, large for two merged objects.
            "roundness": float(abs(extents[1] - extents[2])
                               / max(extents[1], extents[2], 1e-9)),
        })
    return out, info


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pcd", required=True, help="an ascii .pcd file")
    p.add_argument("--plane-thresh", type=float, default=0.004,
                   help="metres; a point this close to the plane is floor")
    p.add_argument("--eps", type=float, default=0.006,
                   help="metres; proximity mode joins points this close")
    p.add_argument("--min-points", type=int, default=120,
                   help="ignore objects with fewer points than this")
    p.add_argument("--cylinder-radius", type=float, default=None,
                   help="metres; fit cylinders of this known radius instead "
                        "of grouping by proximity (a 30 mm pipe is 0.015). "
                        "Use this when parts touch each other")
    p.add_argument("--normal-radius", type=float, default=0.006,
                   help="metres; neighbourhood used to estimate each normal")
    p.add_argument("--cyl-thresh", type=float, default=0.0015,
                   help="metres; how far off the fitted surface still counts")
    p.add_argument("--min-arc-deg", type=float, default=0.0,
                   help="degrees; discard a cylinder fit whose points wrap "
                        "less than this far around its own axis. 0 (the "
                        "default) keeps everything and only reports the arc, "
                        "because a camera seeing one side of a pipe gives "
                        "about 180 degrees legitimately. Raise it for a scan "
                        "that goes all the way round")
    p.add_argument("--stats", action="store_true")
    a = p.parse_args()

    if a.cylinder_radius is not None and not 0.0 < a.cylinder_radius < 1.0:
        raise SystemExit("--cylinder-radius is in METRES and must be between "
                         "0 and 1; got %r (a 30 mm pipe is 0.015, not 15)"
                         % a.cylinder_radius)

    pts = read_pcd(a.pcd)
    boxes, info = fit_boxes(pts, a.plane_thresh, a.eps, a.min_points,
                            radius=a.cylinder_radius,
                            normal_radius=a.normal_radius,
                            cyl_thresh=a.cyl_thresh,
                            min_arc_deg=a.min_arc_deg)
    print("%d points, %d on the dominant plane, %d left"
          % (len(pts), info["plane_points"], info["kept_points"]),
          file=sys.stderr)
    print("%d object(s) by %s" % (len(boxes), info["mode"]), file=sys.stderr)
    if info.get("weak_normals"):
        print("  %d point(s) had too few neighbours for a normal"
              % info["weak_normals"], file=sys.stderr)
    if "unassigned" in info:
        print("  %d point(s) matched no cylinder" % info["unassigned"],
              file=sys.stderr)
    if info.get("thin_arc_rejected"):
        print("  %d fit(s) discarded for wrapping under %.0f deg of their axis"
              % (info["thin_arc_rejected"], a.min_arc_deg), file=sys.stderr)
    # Say so unprompted when the fits look like surface patches rather than
    # whole pipes, which is what a wrong --cylinder-radius produces. The
    # residual stays small in that case, so nothing else here would show it
    # and the operator would read ten confident boxes as ten pipes.
    thin = [b for b in boxes if b.get("arc_deg", 360.0) < 200.0]
    if thin:
        print("  WARNING: %d of %d fit(s) wrap under 200 deg of their own "
              "axis (%s). Either the scan sees one side only, or "
              "--cylinder-radius does not match the real part."
              % (len(thin), len(boxes),
                 ", ".join("%.0f deg" % b["arc_deg"] for b in thin[:6])),
              file=sys.stderr)
    if a.stats:
        for i, b in enumerate(boxes):
            cx, cy, cz = b["centre"]
            rx, ry, rz = b["rotation"]
            ex, ey, ez = b["extents"]
            if "roundness" in b:
                tail = "roundness=%.3f" % b["roundness"]
            else:
                tail = ("radial_rms=%.4f m  arc=%3.0f deg"
                        % (b["radial_rms"], b["arc_deg"]))
            print("  %d centre=(%.3f, %.3f, %.3f)  rpy=(%+.1f, %+.1f, %+.1f) deg"
                  "  extents=(%.3f, %.3f, %.3f)  pts=%4d  %s"
                  % (i, cx, cy, cz, math.degrees(rx), math.degrees(ry),
                     math.degrees(rz), ex, ey, ez, b["n_points"], tail),
                  file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
