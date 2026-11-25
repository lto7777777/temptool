"""Coverage report: which frames of a job still need a person, and why.

The tool's terminal output already said "N frames held no face" and "these
came from a head crop", but only once, only for the frames that run touched,
and never as a list a reviewer could work through. This module judges every
frame of a job from what CVAT holds (reference, hand work and the tool's own
shapes alike) plus whatever the run noted, and sorts each frame into:

  empty       nothing on the frame at all: label it by hand
  suspect     something is there but breaks a guideline rule: fix it
  incomplete  something is there but parts were not placed: finish it
  ok          nothing this module can find wrong (not a guarantee)

The rules are the ones the two course guidelines state and the audits of
jobs 1655 and 2007 measured (2026-11-18). Everything here is pure, so the
same verdict comes out offline, in a dry run and after a push. Nothing is
written to CVAT; the report holds frame numbers, names, links and problem
text, never pixels or coordinates.
"""
import csv
import io
import math

FACE_REGIONS = {"longmaytrai": range(0, 5), "longmayphai": range(5, 10),
                "songmui": range(10, 14), "mattrai": range(14, 22),
                "matphai": range(22, 30), "moingoai": range(30, 42),
                "moitrong": range(42, 50)}
BODY_JOINTS = 17
ORDER = ("empty", "suspect", "incomplete", "ok")
# The face rules that mean the mesh itself is broken, as opposed to the two
# mouth rules (corners 30/36, inner lip inside outer), which depend on which
# landmark the point table picks. Measured on job 2007, 2026-11-19: head-crop
# faces 0.020-0.124 of a face off the reference only ever broke the mouth
# rules, while these fired on the known misfits (6, 18) and on a frame-29 face
# breaking five rules. annotate's head-crop gate rejects on these alone.
SHAPE_RULES = ("is not on the image's left", "is not above",
               "do not run down", "crosses itself")

# One body skeleton a picture is the pose guideline's rule (sections 4 and 6:
# only the driver is labelled, and a second skeleton is an error), as one face
# is the face guideline's. Until 2026-11-22 only the face half was checked.
# MEASURED that day on the 230 photos of the Day 4 keypoint lab: 88 got more
# than one skeleton and the report said nothing about it on any of them.
#
# The frame is marked and nothing is removed, because nothing here can tell
# which figure is the driver. On pictures of one person the tool drew one
# skeleton 127 times in 128 (the lab's 50 "easy" pictures and 78 face crops),
# so a second skeleton nearly always is a second person. No cabin photo with
# two occupants was available to measure who drives. And the 128th picture
# shows why "keep the largest" is not safe: a face filling the frame had 3
# joints seen, and a bystander blurred behind it had 5 over a larger area.
MANY_BODIES = "%d body skeletons labelled; the guideline wants only the driver's"


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------

def _inside(pt, poly):
    x, y = pt
    c = False
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[i - 1]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            c = not c
    return c


def _crosses(a, b, c, d):
    def o(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0


def _simple(poly):
    n = len(poly)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _crosses(poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n]):
                return False
    return True


def _points(shape, sub):
    """{sublabel name: (x, y, outside, occluded)} for a skeleton."""
    out = {}
    for e in shape.get("elements") or []:
        name = sub.get(e.get("label_id"), (None, None))[1]
        p = e.get("points") or []
        if name is not None and len(p) >= 2:
            out[str(name)] = (float(p[0]), float(p[1]), bool(e.get("outside")),
                              bool(e.get("occluded")))
    return out


# --------------------------------------------------------------------------
# the two guideline checks
# --------------------------------------------------------------------------

def face_problems(regions, sub):
    """(level, text) problems of ONE frame's face regions.

    `regions` maps a region label name to the skeleton shapes of that label on
    the frame. Order checks run in the face's own frame (u from the left eye's
    centre to the right eye's, v down the face) so a tilted head is judged the
    way an annotator sees it.
    """
    out = []
    missing = [r for r in FACE_REGIONS if not regions.get(r)]
    if missing and len(missing) < len(FACE_REGIONS):
        out.append(("incomplete", "face region(s) missing: %s" % ", ".join(missing)))
    many = max(len(v) for v in regions.values()) if regions else 0
    if many > 1:
        out.append(("suspect", "%d faces labelled; the guideline wants only the "
                               "driver's" % many))
    P, hidden = {}, 0
    for lab, shapes in regions.items():
        for k, (x, y, off, _occ) in _points(shapes[0], sub).items():
            if not k.isdigit():
                continue
            if off:
                hidden += 1
            else:
                P[int(k)] = (x, y)
    if hidden:
        out.append(("incomplete", "%d face point(s) marked outside" % hidden))
    eye_l = [P[i] for i in FACE_REGIONS["mattrai"] if i in P]
    eye_r = [P[i] for i in FACE_REGIONS["matphai"] if i in P]
    if len(eye_l) < 2 or len(eye_r) < 2:
        return out
    cl = (sum(p[0] for p in eye_l) / len(eye_l), sum(p[1] for p in eye_l) / len(eye_l))
    cr = (sum(p[0] for p in eye_r) / len(eye_r), sum(p[1] for p in eye_r) / len(eye_r))
    if cl[0] >= cr[0]:
        out.append(("suspect", "mattrai (left eye) is not on the image's left of "
                               "matphai"))
        return out                       # the face frame below would be mirrored
    ang = math.atan2(cr[1] - cl[1], cr[0] - cl[0])
    ca, sa = math.cos(-ang), math.sin(-ang)
    U = {i: ((p[0] - cl[0]) * ca - (p[1] - cl[1]) * sa,
             (p[0] - cl[0]) * sa + (p[1] - cl[1]) * ca) for i, p in P.items()}

    def has(*ids):
        return all(i in U for i in ids)

    for brow, eye in (("longmaytrai", "mattrai"), ("longmayphai", "matphai")):
        bv = [U[i][1] for i in FACE_REGIONS[brow] if i in U]
        ev = [U[i][1] for i in FACE_REGIONS[eye] if i in U]
        if bv and ev and not max(bv) < min(ev):
            out.append(("suspect", "%s is not above %s" % (brow, eye)))
    if has(10, 11, 12, 13) and not all(U[a][1] < U[b][1]
                                       for a, b in ((10, 11), (11, 12), (12, 13))):
        out.append(("suspect", "nose points 10-13 do not run down the face"))
    if has(13, 33) and not U[13][1] < U[33][1]:
        out.append(("suspect", "nose tip 13 is not above the upper lip 33"))
    if has(*range(30, 42)):
        rest = [k for k in range(31, 42) if k != 36]
        if not (U[30][0] < min(U[k][0] for k in rest) and
                U[36][0] > max(U[k][0] for k in rest)):
            out.append(("suspect", "outer lip corners 30/36 are not at the ends"))
    if has(*range(30, 50)):
        outer = [P[k] for k in range(30, 42)]
        bad = [k for k in range(42, 50) if not _inside(P[k], outer)]
        if bad:
            out.append(("suspect", "inner lip point(s) %s outside the outer lip"
                        % ",".join(map(str, bad))))
    for name, ring in (("mattrai", (14, 15, 16, 17, 18, 19, 20, 21)),
                       ("matphai", (22, 23, 24, 25, 26, 27, 28, 29))):
        if has(*ring) and not _simple([P[k] for k in ring]):
            out.append(("suspect", "%s contour crosses itself" % name))
    return out


def body_problems(shape, sub):
    """(level, text) problems of ONE 17-joint body skeleton.

    R joints are the even sublabels 2..16 and belong on the image's right of
    their odd twin (HumanPose-17 guideline); a joint marked outside was not
    placed and needs a person to confirm it really cannot be seen.
    """
    out = []
    p = _points(shape, sub)
    off = sorted((int(k) for k, v in p.items() if k.isdigit() and v[2]))
    if off:
        out.append(("incomplete", "%d of %d joints not placed (%s)"
                    % (len(off), BODY_JOINTS, ",".join(map(str, off)))))
    swapped = []
    for r in range(2, BODY_JOINTS, 2):
        a, b = p.get(str(r)), p.get(str(r + 1))
        if a and b and not a[2] and not b[2] and a[0] < b[0]:
            swapped.append("%d/%d" % (r, r + 1))
    if swapped:
        out.append(("suspect", "R joint left of its L twin: %s" % ", ".join(swapped)))
    vis = sorted((int(k), v) for k, v in p.items()
                 if k.isdigit() and not v[2] and not v[3])
    for i, (ka, va) in enumerate(vis):
        for kb, vb in vis[i + 1:]:
            if math.hypot(va[0] - vb[0], va[1] - vb[1]) < 1.0:
                out.append(("suspect", "visible joints %d and %d on one spot" % (ka, kb)))
    return out


# --------------------------------------------------------------------------
# per-frame verdict
# --------------------------------------------------------------------------

def label_maps(labels):
    """({label id: name}, {sublabel id: (parent name, sublabel name)})."""
    top, sub = {}, {}
    for l in labels:
        top[l["id"]] = l["name"]
        for s in l.get("sublabels") or []:
            sub[s["id"]] = (l["name"], str(s["name"]))
    return top, sub


def _is_body(shape, sub):
    names = {sub.get(e.get("label_id"), (None, None))[1]
             for e in shape.get("elements") or []}
    return names == {str(i) for i in range(1, BODY_JOINTS + 1)}


def frame_rows(frames, shapes, labels, notes=None, proposed=()):
    """One row per frame: number, name, status, objects, problems.

    `frames`: [{"number", "name"}] in job order. `shapes`: CVAT shapes whose
    "frame" is the CVAT frame number. `labels`: CVAT label records.
    `notes`: {frame number: [(level, text)]} from the run. `proposed`: shapes
    a dry run would add, judged together with what is already there.
    """
    top, sub = label_maps(labels)
    notes = notes or {}
    by_frame = {}
    for s in list(shapes) + list(proposed):
        by_frame.setdefault(s.get("frame"), []).append(s)
    n_prop = {}
    for s in proposed:
        n_prop[s.get("frame")] = n_prop.get(s.get("frame"), 0) + 1
    rows = []
    for f in frames:
        num = f["number"]
        here = by_frame.get(num, [])
        probs = list(notes.get(num, []))
        regions = {}
        objects = 0
        bodies = []
        for s in here:
            name = top.get(s.get("label_id"), "?")
            if s.get("type") == "skeleton" and name in FACE_REGIONS:
                regions.setdefault(name, []).append(s)
                continue
            objects += 1
            if s.get("type") == "skeleton" and _is_body(s, sub):
                bodies.append(s)
        if len(bodies) > 1:
            probs.append(("suspect", MANY_BODIES % len(bodies)))
        for s in bodies:
            probs += body_problems(s, sub)
        if regions:
            objects += max(len(v) for v in regions.values())
            probs += face_problems(regions, sub)
        if not here:
            probs.insert(0, ("empty", "nothing labelled on this frame"))
        levels = {lv for lv, _ in probs}
        status = next((lv for lv in ORDER if lv in levels), "ok")
        rows.append({"number": num, "name": f.get("name", ""), "status": status,
                     "objects": objects, "proposed": n_prop.get(num, 0),
                     "problems": [t for _, t in probs]})
    return rows


def summary(rows):
    out = {k: 0 for k in ORDER}
    for r in rows:
        out[r["status"]] += 1
    return out


def render(rows, title, link=None, fmt="md"):
    """Markdown (default) or CSV text. `link(number)` gives a CVAT URL."""
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["frame", "status", "objects", "proposed", "problems", "name", "link"])
        for r in rows:
            w.writerow([r["number"], r["status"], r["objects"], r["proposed"],
                        "; ".join(r["problems"]), r["name"],
                        link(r["number"]) if link else ""])
        return buf.getvalue()
    s = summary(rows)
    todo = sorted((r for r in rows if r["status"] != "ok"),
                  key=lambda r: (ORDER.index(r["status"]), r["number"]))
    lines = ["# %s" % title, "",
             "%d frames: %d empty, %d suspect, %d incomplete, %d ok."
             % (len(rows), s["empty"], s["suspect"], s["incomplete"], s["ok"]),
             "",
             "\"ok\" means none of the guideline checks here failed. It does not mean "
             "the labels are right, so a person still looks at every frame.", ""]
    if todo:
        lines += ["## Frames that need a person", "",
                  "| frame | status | objects | what to do |", "|---|---|---|---|"]
        for r in todo:
            cell = str(r["number"])
            if link:
                cell = "[%s](%s)" % (cell, link(r["number"]))
            extra = (" (%d would be added)" % r["proposed"]) if r["proposed"] else ""
            lines.append("| %s | %s | %d%s | %s |"
                         % (cell, r["status"], r["objects"], extra,
                            "; ".join(r["problems"]).replace("|", "/")))
        lines.append("")
    ok = [str(r["number"]) for r in rows if r["status"] == "ok"]
    lines += ["## Frames with nothing flagged", "", ", ".join(ok) if ok else "none", ""]
    return "\n".join(lines)
