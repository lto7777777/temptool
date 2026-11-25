#!/usr/bin/env python3
"""Round-trip one adapter against the LOCAL CVAT, to see what CVAT draws.

Why this exists. Every adapter so far has been verified by rendering its output
with OpenCV and looking at the picture. That proves the geometry is right. It
does not prove CVAT agrees about what the numbers MEAN, and for the cuboid the
two are genuinely separate questions: CVAT carries two incompatible 16-float
layouts under one shape type, and its corner order was read out of
cvat-canvas/src/typescript/cuboid.ts rather than observed. Only a real job
rendered by a real CVAT settles it.

This runs against the local CVAT only. The hosted cohort server's rule is that
its data stays on it, and a round trip like this one creates a task, so pointing
it at the hosted server is refused.

You run this, not the tool: it asks for your CVAT password with getpass, which
keeps it off the screen, off disk and out of shell history. The password becomes
one in-memory token and is never written anywhere.

    python localcheck.py --image <a local jpg or png>
    python localcheck.py --image <...> --task bbox

Afterwards it prints the job URL. Open it and look at the shapes.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import annotate as an  # noqa: E402
import cvatkit as ck  # noqa: E402

# Shapes this helper knows how to ask CVAT to draw, and the label type each
# needs on the task. A label of the wrong type makes CVAT reject the shape.
SHAPE_LABEL_TYPE = {
    "cuboid": "cuboid",
    "rectangle": "rectangle",
    "polygon": "polygon",
    "polyline": "polyline",
    "points": "points",
    "mask": "mask",
}


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", help="one local image to annotate")
    p.add_argument("--images", metavar="DIR",
                   help="a directory of frames, for a task needing a "
                        "SEQUENCE rather than one image. Required for "
                        "tracking, which has nothing to track in one frame")
    p.add_argument("--task", default="cuboid3d", help="which adapter to run")
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--min-track-frames", type=int, default=3)
    p.add_argument("--track-gate", type=float, default=90.0)
    p.add_argument("--skeleton-label", default="person")
    p.add_argument("--kp-conf", type=float, default=0.5)
    p.add_argument("--min-joints", type=int, default=an.DEFAULT_MIN_JOINTS)
    p.add_argument("--hidden", choices=["outside", "occluded"],
                   default="outside")
    p.add_argument("--face-conf", type=float, default=an.DEFAULT_FACE_CONF)
    p.add_argument("--face-upscale", type=int, default=1)
    p.add_argument("--head-crop", action="store_true")
    p.add_argument("--head-model", default="yolo11n-pose.pt")
    p.add_argument("--head-margin", type=float, default=2.2)
    p.add_argument("--point-table", type=an.load_point_map, default=an.FACE50,
                   metavar="FILE")
    p.add_argument("--host", default="http://localhost:8080")
    p.add_argument("--user", help="CVAT username; prompted for if omitted")
    p.add_argument("--name", help="task name; generated if omitted")
    p.add_argument("--model", help="override the adapter's default model")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--hfov", type=float, default=81.0)
    p.add_argument("--ignore-bottom", type=float, default=0.08)
    p.add_argument("--min-area", type=float, default=200.0)
    p.add_argument("--epsilon", type=float, default=an.DEFAULT_EPSILON)
    p.add_argument("--max-subjects", type=int, default=10)
    p.add_argument("--hand-conf", type=float, default=an.DEFAULT_HAND_CONF)
    p.add_argument("--kp-tol", type=float, default=0.25)
    p.add_argument("--iou-match", type=float, default=0.5)
    p.add_argument("--min-agreement", type=float, default=0.0)
    p.add_argument("--corroborate-classes", type=an.csv_list,
                   default=an.DEFAULT_CORROBORATE)
    p.add_argument("--strict-classes", type=an.csv_list, default="")
    p.add_argument("--corroborate-model", default="yolo11s.pt")
    p.add_argument("--corroborate-conf", type=float, default=0.05)
    p.add_argument("--recover-misses", action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument("--recover-model",
                   default="nvidia/segformer-b5-finetuned-cityscapes-1024-1024")
    p.add_argument("--recover-conf", type=float, default=0.25)
    p.add_argument("--recover-min-share", type=float, default=0.30)
    p.add_argument("--min-lane-pixels", type=int, default=120)
    p.add_argument("--lane-step", type=int, default=12)
    p.add_argument("--lane-label")
    p.add_argument("--point-label")
    p.add_argument("--classes")
    a = p.parse_args()

    if not ck.is_local_host(a.host):
        raise SystemExit(
            "refusing to run against %s. This creates a task and uploads an "
            "image, and only the local CVAT is cleared for that." % a.host)
    if bool(a.image) == bool(a.images):
        raise SystemExit("pass exactly one of --image (a file) or --images "
                         "(a directory of frames)")
    if a.image and not os.path.isfile(a.image):
        raise SystemExit("no such image: %s" % a.image)
    if a.images and not os.path.isdir(a.images):
        raise SystemExit("no such directory: %s" % a.images)

    reg = an.load_registry()
    if a.task not in reg:
        raise SystemExit("unknown task %r; have %s"
                         % (a.task, ", ".join(sorted(reg))))
    spec = reg[a.task]
    is_skeleton = spec["shape"] == "skeleton"
    label_type = SHAPE_LABEL_TYPE.get(spec["shape"])
    if label_type is None and not is_skeleton:
        raise SystemExit("this helper cannot build a %r task yet" % spec["shape"])

    # The CLI's own resolver, so this harness runs what annotate.py runs: the
    # same model fallback, class filter and default judges. A hard-coded
    # empty ensemble here once made bbox skip the judge the CLI runs.
    a.ensemble = None
    an.resolve_options(a, spec)
    a.trust_weights = False

    # Run the adapter offline FIRST. A model failure then costs nothing on the
    # server, and only a run that actually produced shapes is worth a task.
    if a.images:
        # Sorted by NAME and re-indexed from zero, so that the local frame
        # index equals the frame index CVAT will assign. CVAT sorts uploads
        # lexicographically, so any other local ordering would annotate the
        # right boxes onto the wrong frames.
        try:
            frames = sorted(ck.local_frames(os.path.abspath(a.images)),
                            key=lambda f: f["name"])
        except ck.BadInput as e:
            raise SystemExit(str(e))
        for i, f in enumerate(frames):
            f["index"] = i
        paths = [os.path.join(os.path.abspath(a.images), f["name"])
                 for f in frames]
    else:
        here = os.path.dirname(os.path.abspath(a.image))
        try:
            found = ck.local_frames(here)
        except ck.BadInput:
            found = []
        frames = [f for f in found if f["name"] == os.path.basename(a.image)]
        if not frames:
            raise SystemExit("could not load %s" % a.image)
        frames[0]["index"] = 0
        paths = [os.path.abspath(a.image)]
    probe = {n: i + 1 for i, n in enumerate(
        an.CITYSCAPES19 + an.BDD_DET + an.BDD_AREA + an.BDD_LANE)}
    print("running adapter %r offline first" % a.task, file=sys.stderr)
    shapes, totals = an.ADAPTERS[a.task](frames, probe, a)
    kind = spec.get("kind", "shapes")
    noun = "track" if kind == "tracks" else "shape"
    if not shapes:
        raise SystemExit("the adapter produced no %ss, so there is nothing "
                         "to look at. Not creating a task." % noun)
    used = sorted(totals)
    print("offline run: %d %s(s), classes %s"
          % (len(shapes), noun, ", ".join(used)), file=sys.stderr)

    token = ck.token_for(a.host, a.user)
    name = a.name or ("localcheck %s %s"
                      % (a.task, time.strftime("%Y-%m-%d %H:%M")))
    if is_skeleton:
        # A skeleton label cannot come from build_labels: it carries one
        # sublabel per joint plus the SVG template that holds the edges.
        lab = ck.skeleton_label(a.skeleton_label, an.COCO17,
                                an.COCO17_EDGES, an.COCO17_TEMPLATE)
        task_id = ck.create_task(a.host, token, name, None, None,
                                 labels=[lab])
        print("created task %d (%r), skeleton label %r with %d sublabels and "
              "%d edges" % (task_id, name, a.skeleton_label, len(an.COCO17),
                            len(an.COCO17_EDGES)), file=sys.stderr)
    else:
        task_id = ck.create_task(a.host, token, name, used, label_type)
        print("created task %d (%r), labels %s as type %r"
              % (task_id, name, ", ".join(used), label_type), file=sys.stderr)
    ck.upload_task_files(a.host, token, task_id, paths)
    meta = ck.wait_for_frames(a.host, token, task_id)
    print("frames ready: %d" % len(meta["frames"]), file=sys.stderr)
    if len(meta["frames"]) != len(frames):
        raise SystemExit(
            "uploaded %d file(s) but the task reports %d frame(s). The frame "
            "indices the adapter used would not line up with the server's, so "
            "nothing is being pushed." % (len(frames), len(meta["frames"])))

    jobs = ck.get(a.host, "/api/jobs?task_id=%d" % task_id, token)["results"]
    job_id = jobs[0]["id"]
    print("job %d, task dimension %s"
          % (job_id, ck.job_dimension(a.host, token, job_id)), file=sys.stderr)

    # Re-key the shapes onto THIS job's real label ids.
    if is_skeleton:
        parent_id, joint_ids = ck.skeleton_label_ids(a.host, token, job_id,
                                                     a.skeleton_label)
        missing = [j for j in an.COCO17 if j not in joint_ids]
        if missing:
            raise SystemExit("the task's skeleton label is missing sublabels "
                             "%s; nothing pushed" % ", ".join(missing))
        # Re-keyed BY POSITION, not by the placeholder ids the offline run
        # used. The adapter emits one element per joint in COCO17 order and
        # says so, which makes position the reliable join; matching on the
        # placeholder value would be arithmetic on a number invented to be
        # obviously fake.
        for s in shapes:
            s["label_id"] = parent_id
            for j, e in enumerate(s["elements"]):
                e["label_id"] = joint_ids[an.COCO17[j]]
        ck.push_shapes(a.host, token, job_id, shapes)
        print("pushed %d skeleton(s), %d joint element(s)"
              % (len(shapes), sum(len(s["elements"]) for s in shapes)),
              file=sys.stderr)
        print("server says: %s"
              % json.dumps(ck.verify_push(a.host, token, job_id)),
              file=sys.stderr)
        for line in ck.cleanup_hint(a.host, task_id):
            print("note: " + line, file=sys.stderr)
        print()
        print("%s/tasks/%d/jobs/%d" % (a.host.rstrip("/"), task_id, job_id))
        return 0

    real = ck.label_ids(a.host, token, job_id)
    back = {v: k for k, v in probe.items()}
    out = []
    for s in shapes:
        # A track carries the label; a tracked shape inside it does not. So
        # the re-key happens at the same level for both, on the object the
        # adapter returned.
        nm = back[s["label_id"]]
        if nm not in real:
            continue
        s = dict(s)
        s["label_id"] = real[nm]
        out.append(s)
    if kind == "tracks":
        ck.push_tracks(a.host, token, job_id, out, len(meta["frames"]))
        print("pushed %d track(s)" % len(out), file=sys.stderr)
        print("server says: %s"
              % json.dumps(ck.verify_tracks(a.host, token, job_id)),
              file=sys.stderr)
    else:
        ck.push_shapes(a.host, token, job_id, out)
        print("pushed %d shape(s)" % len(out), file=sys.stderr)
        print("server says: %s"
              % json.dumps(ck.verify_push(a.host, token, job_id)),
              file=sys.stderr)
    for line in ck.cleanup_hint(a.host, task_id):
        print("note: " + line, file=sys.stderr)
    print()
    print("%s/tasks/%d/jobs/%d" % (a.host.rstrip("/"), task_id, job_id))
    return 0


if __name__ == "__main__":
    sys.exit(main())
