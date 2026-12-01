#!/usr/bin/env python3
"""Run every adapter on fixed inputs and check the shape counts have not moved.

    python regress.py              # all tasks
    python regress.py --only lane  # one
    python regress.py --list       # show the invocations without running them

WHY THIS FILE EXISTS. The regression was a sentence in the README --
`seg 161 | drivable 3 | lane 8 | bbox 40 | face 2 | hand 2 | pose 3 |
cuboid3d 4` -- quoted across ten iterations of work with no command behind it.
Reconstructing it took six attempts: lane refuses to run without
--lane-label, face and hand without --point-label, cuboid3d needs
--ignore-bottom 0.10 on dashclean, and bbox 40 is yolo11n, not yolo11s, which
gives 52. Four of the eight invocations in my head were wrong.

A remembered number is a historical observation. It cannot fail, so it cannot
protect anything. The counts below are the same numbers, but now they are
executable, and the exact flags that produce them are written down where they
cannot rot.

The fixtures live in ./fixtures because the originals were in a per-session
scratchpad that is deleted between sessions. That is the other half of why
this was never reproducible.

A changed count is something to investigate, never something to paste in here
as the new expectation.
"""
import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")

# task -> (fixture directory, extra flags, expected shapes, expected frames)
CASES = {
    # 161 -> 162 on 2026-11-16, investigated rather than pasted in: the +1 is
    # one real person the segmenter merged into a bus, recovered from the
    # second segmenter's outline (B2). --no-recover-misses gives 161 again.
    "seg":      ("segtest",   [], 162, 3),
    # 40 -> 52 on 2026-11-22, investigated (backlog P16): the DEFAULT changed.
    # yolo11s proposes now and yolo11n judges, and this case runs the default
    # where it used to pin yolo11n. The 12 extra boxes were looked at with
    # the rest of what only yolo11s finds on these frames: 15 of its 16
    # unconfirmed boxes are right. --model yolo11n.pt gives 40 again.
    "bbox":     ("segtest",   [], 52, 3),
    # 3 -> 2 on 2026-11-16, investigated (B15): the third "person" was a
    # raised fist in pointing_up.jpg, 1 joint of 17 scored above 0.5. pose
    # now drops a figure with fewer than --min-joints joints seen, as
    # skeleton always did (5 then, 3 since B18; the fist is dropped either
    # way). --kp-conf 0 --min-joints 0 gives 3 again.
    "pose":     ("mptest",    [], 2, 4),
    "face":     ("mptest",    ["--point-label", "person"], 2, 4),
    # 14 = the same 2 faces as `face`, each written as the week-2 job's SEVEN
    # region skeletons instead of one 478-point cloud. Offline the point
    # table's own label names stand in for a job's labels. Zero on
    # cats_and_dogs.jpg, and pointing_up.jpg also yields no face at
    # --face-conf 0.3, which is the recall limit this task carries.
    "faceskel": ("mptest",    [], 14, 4),
    # 2 -> 4 on 2026-11-16, investigated (B16): of the 5 hands visible in
    # these 4 images MediaPipe's default 0.5 found 2. The --hand-conf 0.3
    # pass adds the hand tucked under business-person's arm and the portrait's
    # right hand, both looked at and right, both scored 0.4 for review.
    # --hand-conf 0.5 gives 2 again.
    "hand":     ("mptest",    ["--point-label", "person"], 4, 4),
    "lane":     ("dashclean", ["--lane-label", "lane/single white"], 8, 1),
    "drivable": ("dashclean", [], 3, 1),
    "cuboid3d": ("dashclean", ["--ignore-bottom", "0.10"], 4, 1),
    # tracking counts TRACKS, not shapes: 10 identities across 20 frames of
    # the pan sequence. See fixtures/panseq.py for what that sequence is and,
    # more importantly, what it does not contain.
    "tracking": ("panseq", ["--model", "yolo11n.pt"], 10, 20),
    # 2 skeletons over 4 images: one figure (the raised fist, 1 joint) is
    # dropped by --min-joints, and two fixtures hold no people at all. No --model, so
    # this exercises the registry DEFAULT. Pinning the nano model here would
    # have left the default untested, and the default is the part that was
    # wrong: nano placed a left wrist 600 px out at confidence 0.875.
    "skeleton": ("mptest", [], 2, 4),
    # Same model and the same regions as seg, emitted as masks: 86 regions
    # where the polygon path produced 161 outlines, because one region can
    # break into several polygons and a mask never does.
    # 86 -> 87 for the same recovered person; see "seg" above.
    "segmask": ("segtest", [], 87, 3),
    # TRACKS of 3D cuboids over job 2801's 40 point clouds (two sequences of
    # 20), kept under their own names so the sequences can be found. 106 =
    # the 111 the score floors keep (69 vehicles, 37 barriers, 5 pedestrians,
    # the set the judged tracks came from) less the 5 the second model does not
    # see (2026-11-25; 111 with --no-lidar-judge). 106 -> 95 on 2026-11-26 when
    # a sweep's same-object boxes from different heads stopped starting second
    # tracks (track3d.SAME_OBJECT_IOU): 11 pairs of tracks lying on top of each
    # other became 1 (a barrier split, not a same-sweep duplicate), and every
    # track judged real still has its boxes in a written track. README, "lidar3d".
    # 95 -> 78 on 2026-11-30 when the default became the single-sweep fine-tuned
    # weights with their floors (lidar3d.WEIGHTS_FT, track3d.MIN_SCORE), investigated
    # with cuboid3d_eval/course_check.py: barriers 34 -> 23, cars 44 -> 39, trailers
    # 6 -> 5. Of the tracks judged by eye, 7 real ones are no longer written (5
    # barriers, a trailer, a car) and 1 real car is newly written; the published
    # weights, run the same way, still give exactly 95.
    # 78 -> 73 on 2026-12-01 when the default became the weights fine-tuned on
    # keyframes and the sweeps between them (lidar3d.WEIGHTS_FT, same floors):
    # barriers 23 -> 22, cars 39 -> 37, trucks 4 -> 2, overlapping pairs 1 -> 0.
    # Of the tracks judged by eye, 1 unclear car is no longer written and 1 real
    # trailer is newly written (cuboid3d_eval/out/course_check_sweeps.json); the
    # earlier fine-tune (lidar3d.WEIGHTS_FT_PREV) still gives 78.
    "lidar3d": ("lidar2801", [], 73, 40),
}

# The point-cloud fitting is not a CVAT adapter and has no shape count, so it
# is scored against ground truth instead: objects found, worst centre error in
# mm, worst axis error in degrees.
PCD = {
    "pcd3d spread/proximity":  ("bin.pcd", [], 4, 2.5, 3.0),
    "pcd3d spread/cylinder":   ("bin.pcd", ["--cylinder-radius", "0.015"],
                                4, 1.0, 1.0),
    "pcd3d touching/cylinder": ("touch.pcd", ["--cylinder-radius", "0.015"],
                                4, 1.5, 1.5),
}

# Joints the pose model is expected to SEE on its fixture, for the two tasks
# that write joints. A count of figures cannot tell a whole person from a
# scrap of one. MEASURED 2026-11-21 (backlog P6): shown the same pictures at
# 1280 instead of its own 640, the model still returns 2 figures on mptest, so
# "2 shapes" holds, but they are the lower halves of the two people with 3
# and 4 joints where the whole figures have 13 and 11.
JOINTS = {"pose": 24, "skeleton": 24}
JOINT_LINE = {
    # pose leaves hidden joints out: "10 hidden joint(s) left out of 2 figure(s)"
    "pose": re.compile(r"(\d+) hidden joint\(s\) left out of (\d+) figure\(s\)"),
    # skeleton keeps all 17 and marks them: "10 joint(s) of 34 marked outside"
    "skeleton": re.compile(r"(\d+) joint\(s\) of (\d+) marked"),
}

# What the default bbox run should say about its judge: (confirmed, left for
# review). A count of boxes cannot tell whether a judge ran at all. Until
# 2026-11-22 the path the guided mode recommended wrote the same 52 boxes
# with no review score on any of them, because its model was also the only
# judge the registry listed (backlog P16).
REVIEWED = {"bbox": (36, 16)}
REVIEW_LINE = re.compile(r"boxes: (\d+) confirmed by a judge, (\d+) left for review")

COUNT = re.compile(r"(\d+) (?:shapes|tracks) over (\d+) frames")
GAPPY = re.compile(r"(\d+) track\(s\) kept, spans .*?; (\d+) had gaps")


def joints_seen(task, text):
    """Joints the pose model saw, read from a pose or skeleton run's own
    summary line. None when the run printed no such line."""
    m = JOINT_LINE[task].search(text)
    if not m:
        return None
    hidden, other = int(m.group(1)), int(m.group(2))
    return (17 * other if task == "pose" else other) - hidden


def joint_check(task, text):
    """(joints seen, matches the record) for a task with joints on record,
    None for every other task. A run with no summary line does not match."""
    if task not in JOINTS:
        return None
    seen = joints_seen(task, text)
    return seen, seen == JOINTS[task]


def review_check(task, text):
    """((confirmed, for review), matches the record) for a task whose judge is
    on record, None for every other task. A run in which no judge reported
    does not match."""
    if task not in REVIEWED:
        return None
    m = REVIEW_LINE.search(text)
    got = (int(m.group(1)), int(m.group(2))) if m else None
    return got, got == REVIEWED[task]


def invocation(task):
    folder, extra, _, _ = CASES[task]
    return ([sys.executable, "annotate.py", "--task", task,
             "--images", os.path.join(FIX, folder)] + extra
            + ["--dry-run", "--stats"])


def run_task(task):
    r = subprocess.run(invocation(task), cwd=HERE, capture_output=True,
                       text=True, timeout=900)
    text = r.stdout + r.stderr
    hits = COUNT.findall(text)
    if not hits:
        # A refusal prints a reason and no count. Surface that reason rather
        # than reporting zero shapes, which would look like a model failure.
        why = [l for l in text.splitlines()
               if l.strip() and not l.startswith(("WARNING", "INFO", "W0000"))]
        return None, None, (why[-1][:160] if why else "no output"), text
    shapes, frames = hits[-1]
    return int(shapes), int(frames), None, text


def run_pcd(name):
    pcd, extra, _, _, _ = PCD[name]
    cmd = ([sys.executable, os.path.join(FIX, "scene.py"), "score",
            "--pcd", os.path.join(FIX, pcd)] + extra)
    r = subprocess.run(cmd, cwd=FIX, capture_output=True, text=True,
                       timeout=900)
    text = r.stdout + r.stderr
    m = re.search(r"distinct fits matched: (\d+) of (\d+); "
                  r"worst centre ([\d.]+) mm, worst axis ([\d.]+) deg", text)
    if not m:
        why = [l for l in text.splitlines() if l.strip()]
        return None, (why[-1][:160] if why else "no output")
    return (int(m.group(1)), float(m.group(3)), float(m.group(4))), None


def identity_control():
    """Does the tracking number come from identity, or just from detection?

    The same 20 frames in scrambled order hold the same objects, so any count
    driven by DETECTION alone cannot move. A count driven by IDENTITY has to
    collapse, because consecutive frames no longer follow one another. Without
    this comparison "10 tracks over 20 frames" is a number with no way of
    being wrong, which is the same defect as a quality field nobody ever ran
    against a failure.

    The assertion is the DIRECTION of the difference, not either number, so it
    does not break when a detector or tracker version shifts the counts.
    """
    out = {}
    for name, folder in (("ordered", "panseq"), ("shuffled", "panshuf")):
        r = subprocess.run(
            [sys.executable, "annotate.py", "--task", "tracking",
             "--images", os.path.join(FIX, folder), "--model", "yolo11n.pt",
             "--dry-run", "--stats"],
            cwd=HERE, capture_output=True, text=True, timeout=900)
        text = r.stdout + r.stderr
        m, g = COUNT.search(text), GAPPY.search(text)
        if not m or not g:
            return None, "could not read the counts for %s" % name
        out[name] = (int(m.group(1)), int(g.group(2)))
    return out, None


def cuboid_consistency():
    """Does each projected cuboid land on the model's OWN 2D box?

    The shape count cannot see where a cuboid is drawn. From the day the task
    was built every cuboid sat half a car's height too high, because the
    model's box centre was read as a bottom centre, and the count stayed 4
    throughout. The model also returns a plain 2D box for each detection,
    which shares no code with the projection, so the two agreeing is a check
    a count can never be. MEASURED: IoU 0.30-0.42 before the fix, 0.62-0.90
    after; the 0.5 bar sits in the gap.
    """
    sys.path.insert(0, HERE)
    import numpy as np
    from PIL import Image
    import annotate as an
    model = an.load_registry()["cuboid3d"]["default_model"]
    sess, ih, iw = an.mono3d_session(os.path.join(HERE, model))
    img = np.array(Image.open(os.path.join(FIX, "dashclean", "frame.png"))
                   .convert("RGB"))
    dets, P = an.mono3d_detect(sess, ih, iw, img, 81.0)
    cutoff = img.shape[0] * 0.90          # the regression's --ignore-bottom 0.10
    worst, n = None, 0
    for d in dets:
        if d["score"] < 0.25 or an.MONO3D_TO_BDD.get(d["name"]) is None:
            continue
        pts = an.cuboid_corners(d["xyz"], d["whl"], d["theta"], P)
        if pts is None or min(p[1] for p in pts) >= cutoff:
            continue
        us, vs = [p[0] for p in pts], [p[1] for p in pts]
        a, b = [min(us), min(vs), max(us), max(vs)], d["box2d"]
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
                 - ix * iy)
        iou = ix * iy / union if union > 0 else 0.0
        worst = iou if worst is None else min(worst, iou)
        n += 1
    return n, worst


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=sorted(CASES) + sorted(PCD))
    ap.add_argument("--list", action="store_true",
                    help="print the exact command for each task and stop")
    ap.add_argument("--skip-slow", action="store_true",
                    help="skip seg, which loads mask2former and takes minutes")
    a = ap.parse_args()

    if a.list:
        for task in sorted(CASES):
            print("%-9s %s" % (task, " ".join(invocation(task)[1:])))
        return 0

    if not os.path.isdir(FIX):
        raise SystemExit(
            "no fixtures/ directory next to regress.py. The images and point "
            "clouds the counts below refer to are not optional: without them "
            "there is nothing to compare against. See the module docstring.")

    tasks = [a.only] if a.only in CASES else ([] if a.only else sorted(CASES))
    if a.skip_slow and "seg" in tasks:
        tasks.remove("seg")

    bad, line = [], []
    joint_checks = 0
    for task in tasks:
        want_s, want_f = CASES[task][2], CASES[task][3]
        got_s, got_f, why, text = run_task(task)
        if why is not None:
            print("  %-9s REFUSED: %s" % (task, why))
            bad.append(task)
            continue
        ok = (got_s, got_f) == (want_s, want_f)
        print("  %-9s %3d %s over %d frames   %s"
              % (task, got_s, "tracks" if task == "tracking" else "shapes", got_f,
                 "ok" if ok else "EXPECTED %d over %d" % (want_s, want_f)))
        line.append("%s %d" % (task, got_s))
        if not ok:
            bad.append(task)
        joints = joint_check(task, text)
        if joints is not None:
            joint_checks += 1
            seen, ok = joints
            print("  %-26s %s of %d joints seen   %s"
                  % (task + " joints", "none" if seen is None else seen, 17 * got_s,
                     "ok" if ok else "EXPECTED %d; the figures are not the whole "
                     "people they were" % JOINTS[task]))
            if not ok:
                bad.append(task + " joints")
        reviewed = review_check(task, text)
        if reviewed is not None:
            joint_checks += 1
            got, ok = reviewed
            print("  %-26s %s   %s"
                  % (task + " judge", "no judge reported" if got is None
                     else "%d confirmed, %d for review" % got,
                     "ok" if ok else "EXPECTED %d confirmed, %d for review"
                     % REVIEWED[task]))
            if not ok:
                bad.append(task + " judge")

    pcds = [a.only] if a.only in PCD else ([] if a.only else sorted(PCD))
    for name in pcds:
        _, _, want_n, max_c, max_axis = PCD[name]
        got, why = run_pcd(name)
        if why is not None:
            print("  %-26s FAILED: %s" % (name, why))
            bad.append(name)
            continue
        n, centre, axis = got
        ok = n == want_n and centre <= max_c and axis <= max_axis
        print("  %-26s %d/%d objects, centre %.1f mm, axis %.2f deg   %s"
              % (name, n, want_n, centre, axis,
                 "ok" if ok else
                 "EXPECTED %d objects within %.1f mm / %.1f deg"
                 % (want_n, max_c, max_axis)))
        if not ok:
            bad.append(name)

    if not a.only or a.only == "tracking":
        got, why = identity_control()
        if why is not None:
            print("  %-26s FAILED: %s" % ("tracking identity", why))
            bad.append("tracking identity")
        else:
            o_tracks, o_gaps = got["ordered"]
            s_tracks, s_gaps = got["shuffled"]
            ok = o_tracks < s_tracks and o_gaps < s_gaps
            print("  %-26s ordered %d tracks/%d gappy vs shuffled %d/%d   %s"
                  % ("tracking identity", o_tracks, o_gaps, s_tracks, s_gaps,
                     "ok" if ok else
                     "EXPECTED ordered to be lower on both; the count is not "
                     "coming from identity"))
            if not ok:
                bad.append("tracking identity")

    extra = 0
    if not a.only or a.only == "cuboid3d":
        extra = 1
        n, worst = cuboid_consistency()
        ok = n > 0 and worst is not None and worst >= 0.5
        print("  %-26s %d cuboids, worst IoU with the model's own 2D box %.2f   %s"
              % ("cuboid3d self-consistency", n, worst or 0.0,
                 "ok" if ok else "EXPECTED every cuboid at IoU >= 0.50; a "
                 "cuboid is not drawn where the model says the object is"))
        if not ok:
            bad.append("cuboid3d self-consistency")

    if line:
        print("\n  " + " | ".join(line))
    if bad:
        print("\n%d case(s) off the recorded baseline: %s"
              % (len(bad), ", ".join(bad)))
        print("Investigate the change. Do not edit the expected numbers here "
              "until you know why they moved.")
        return 1
    print("\nall %d case(s) match the recorded baseline"
          % (len(tasks) + joint_checks + len(pcds) + extra))
    return 0


if __name__ == "__main__":
    sys.exit(main())
