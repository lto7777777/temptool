#!/usr/bin/env python3
"""Push every demo to the LOCAL CVAT, one task each, asking once for a login.

    set CVAT_TOKEN=...            (optional; otherwise it prompts once)
    python demo_push.py --user <your cvat user>
    python demo_push.py --user <...> --only 4 --only 8

Why this exists next to localcheck.py: that one round-trips a SINGLE adapter
and asks for a password every run, which is fine for checking one thing and
useless for twelve. The token is fetched once here and reused for every task.

It refuses any host that is not local. These runs create tasks and upload
images, and only your own CVAT is cleared for that.

TWELVE TASKS IS A LOT TO LEAVE LYING AROUND. Every one is named "demo NN ..."
so they group together at <host>/tasks, and nothing here can delete them:
cvatkit has no delete path by design. Removing them is Actions, Delete in the
interface.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import annotate as an  # noqa: E402
import cvatkit as ck  # noqa: E402
import demo  # noqa: E402
import pcd3d  # noqa: E402

FIX = demo.FIX

# n, task, fixture folder, CVAT label type, adapter kwargs
PLAN = [
    (1, "bbox", "segtest", "rectangle", {"model": "yolo11n.pt",
                                         "ensemble": ["yolo11s.pt"]}),
    (2, "tracking", "panseq", "rectangle", {}),
    (3, "seg", "segtest", "polygon", {}),
    (4, "segmask", "segtest", "mask", {}),
    (5, "drivable", "dashclean", "polygon", {}),
    (6, "lane", "dashclean", "polyline", {"lane_label": "lane/single white"}),
    (7, "pose", "mptest", "points", {"point_label": "person"}),
    (8, "skeleton", "mptest", "skeleton", {}),
    (9, "face", "mptest", "points", {"point_label": "person"}),
    (10, "hand", "mptest", "points", {"point_label": "person"}),
    (11, "cuboid3d", "dashclean", "cuboid", {"ignore_bottom": 0.10}),
    (12, "pcd3d", None, "cuboid", {}),
]


def push_image_demo(host, token, n, task, folder, label_type, kw):
    """One demo: run the adapter, make a task, upload, push what it produced."""
    reg = an.load_registry()[task]
    kind = reg.get("kind", "shapes")
    a = demo.Args(task, kw.pop("model", None) or reg["default_model"], **kw)

    frames = demo.frames_from(folder)
    shapes, totals = an.ADAPTERS[task](frames, demo.PROBE, a)
    if not shapes:
        return None, "the adapter produced nothing, so no task was created"
    used = sorted(totals)

    name = "demo %02d %s" % (n, task)
    if label_type == "skeleton":
        labels = [ck.skeleton_label(a.skeleton_label, an.COCO17,
                                    an.COCO17_EDGES, an.COCO17_TEMPLATE)]
        task_id = ck.create_task(host, token, name, None, None, labels=labels)
    else:
        task_id = ck.create_task(host, token, name, used, label_type)

    paths = [os.path.join(FIX, folder, f["name"]) for f in frames]
    ck.upload_task_files(host, token, task_id, paths)
    meta = ck.wait_for_frames(host, token, task_id)
    if len(meta["frames"]) != len(frames):
        return None, ("uploaded %d file(s) but the task reports %d frame(s); "
                      "nothing pushed" % (len(frames), len(meta["frames"])))

    job_id = ck.get(host, "/api/jobs?task_id=%d" % task_id,
                    token)["results"][0]["id"]

    if label_type == "skeleton":
        parent_id, joint_ids = ck.skeleton_label_ids(host, token, job_id,
                                                     a.skeleton_label)
        for s in shapes:
            s["label_id"] = parent_id
            for j, e in enumerate(s["elements"]):
                e["label_id"] = joint_ids[an.COCO17[j]]
        ck.push_shapes(host, token, job_id, shapes)
        return (task_id, job_id, len(shapes), "skeletons"), None

    real = ck.label_ids(host, token, job_id)
    out = []
    for s in shapes:
        nm = demo.BACK.get(s["label_id"])
        if nm not in real:
            continue
        s = dict(s)
        s["label_id"] = real[nm]
        out.append(s)
    if not out:
        return None, "no shape's class exists as a label on the new task"

    if kind == "tracks":
        ck.push_tracks(host, token, job_id, out, len(meta["frames"]))
        return (task_id, job_id, len(out), "tracks"), None
    ck.push_shapes(host, token, job_id, out)
    return (task_id, job_id, len(out), "shapes"), None


def push_pcd_demo(host, token, n, scene="touching"):
    """Demo 12: fit the bin cloud and push real 3D cuboids.

    THIS IS THE BRIDGE THAT WAS MISSING. pcd3d could fit pipes and cvatkit
    could write a 3D cuboid, but nothing joined them, so the fitted poses had
    never been seen in CVAT. Rotation passes straight through because both
    sides are radians: euler_from_matrix returns them, and the run that
    settled CVAT's convention used math.radians(45).

    WHICH SCENE, AND WHY IT MATTERS FOR MORE THAN LOOKS. "touching" is the
    headline case, four pipes with surfaces in contact that proximity
    clustering cannot separate. It CANNOT test the rx/ry rotation axes,
    which have never been seen rendered: all four pipes lie flat, and roll
    about a pipe's own axis is invisible anyway because the cross-section is
    square, so a 30x30 box turned 90 degrees looks identical. "spread" holds
    a pipe pitched 25 degrees and is the scene that would actually settle ry.
    """
    stem = "touch" if scene == "touching" else "bin"
    pcd = os.path.join(FIX, stem + ".pcd")
    with open(os.path.join(FIX, stem + ".truth.json"), encoding="utf-8") as fh:
        truth = json.load(fh)
    boxes, _ = pcd3d.fit_boxes(pcd3d.read_pcd(pcd), radius=truth["radius"])
    if not boxes:
        return None, "no pipes were fitted, so there is nothing to push"

    name = "demo %02d pcd3d %s" % (n, scene)
    task_id = ck.create_task(host, token, name, ["pipe"], "cuboid")
    ck.upload_task_data(host, token, task_id, pcd, "application/octet-stream")
    ck.wait_for_frames(host, token, task_id)
    job_id = ck.get(host, "/api/jobs?task_id=%d" % task_id,
                    token)["results"][0]["id"]

    dim = ck.job_dimension(host, token, job_id)
    if dim != "3d":
        return None, ("CVAT made this a %r task, not 3d, so the point cloud "
                      "was not recognised and the 3D layout must not be sent"
                      % dim)

    lab = ck.label_ids(host, token, job_id)
    shapes = []
    for b in boxes:
        shapes.append(ck.cuboid_3d(
            lab["pipe"], 0,
            [float(v) for v in b["centre"]],
            [float(v) for v in b["rotation"]],      # radians, as CVAT wants
            [float(v) for v in b["extents"]]))      # FULL extent per axis
    ck.push_shapes(host, token, job_id, shapes)
    return (task_id, job_id, len(shapes), "3D cuboids"), None


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="http://localhost:8080")
    p.add_argument("--user", help="CVAT username; prompted for if omitted")
    p.add_argument("--only", type=int, action="append",
                   help="push just this demo number; repeatable")
    p.add_argument("--pcd-scene", choices=("touching", "spread"),
                   default="touching",
                   help="which bin scene demo 12 uses. 'spread' holds a pipe "
                        "pitched 25 degrees and is the one that would finally "
                        "test the rx/ry rotation axes in CVAT's 3D viewer; "
                        "'touching' is the headline case of pipes in contact")
    a = p.parse_args()

    if not ck.is_local_host(a.host):
        raise SystemExit(
            "refusing to run against %s. Each demo creates a task and "
            "uploads data, and only the local CVAT is cleared for that."
            % a.host)

    wanted = set(a.only) if a.only else {row[0] for row in PLAN}
    # Asked for once, before any work, so a password prompt cannot appear
    # halfway through a ten-minute run of model loading.
    token = ck.token_for(a.host, a.user)

    done, failed = [], []
    for n, task, folder, label_type, kw in PLAN:
        if n not in wanted:
            continue
        print("\n=== demo %d: %s ===" % (n, task), file=sys.stderr)
        try:
            if task == "pcd3d":
                res, why = push_pcd_demo(a.host, token, n, a.pcd_scene)
            else:
                res, why = push_image_demo(a.host, token, n, task, folder,
                                           label_type, dict(kw))
        except Exception as e:                      # noqa: BLE001
            # One failure must not strand the other eleven, and the reason is
            # reported rather than swallowed.
            res, why = None, "%s: %s" % (type(e).__name__, e)
        if res is None:
            print("  FAILED: %s" % why, file=sys.stderr)
            failed.append((n, task, why))
            continue
        task_id, job_id, count, noun = res
        print("  pushed %d %s into task %d / job %d"
              % (count, noun, task_id, job_id), file=sys.stderr)
        done.append((n, task, task_id, job_id, count, noun))

    print()
    print("%-4s %-10s %-8s %-7s %-22s %s"
          % ("#", "task", "task id", "job", "pushed", "open"))
    for n, task, task_id, job_id, count, noun in done:
        print("%-4d %-10s %-8d %-7d %-22s %s/tasks/%d/jobs/%d"
              % (n, task, task_id, job_id, "%d %s" % (count, noun),
                 a.host.rstrip("/"), task_id, job_id))
    for n, task, why in failed:
        print("%-4d %-10s %s" % (n, task, "FAILED: " + why))
    if done:
        print()
        print("All of these are named 'demo NN ...', so they group together "
              "at %s/tasks." % a.host.rstrip("/"))
        print("Nothing here can delete them: removing one is Actions, Delete "
              "in the interface.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
