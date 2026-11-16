#!/usr/bin/env python3
"""Settle the 3D cuboid convention against a real CVAT, using a known scene.

CVAT's source fixes the LAYOUT of a 3D cuboid, (position, rotation, scale,
then seven zeros), and says nothing about the CONVENTION: whether position is
the box centre or its base, whether scale is a full extent or a half extent,
and which axis carries yaw. Those are not answerable by reading, so this
answers them by experiment.

The method is to take the guesswork out of the target rather than out of the
tool. The point cloud is synthetic and its objects sit at poses chosen in
advance, so the right answer is known before CVAT is asked. Push a cuboid built
from those same numbers and look: either it wraps the cluster of points or it
misses in a way that names the mistake. A box at twice the size means scale is
a half extent. A box floating half a height too high means position is the
base. A box square-on where the cluster lies at forty-five degrees means yaw is
on the wrong axis.

Real LiDAR would be worse for this, not better, because it carries no ground
truth to check against.

Local CVAT only: this creates a task, and the hosted server's data stays on it.

    python localcheck3d.py --pcd <scene.pcd> --user <name>
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cvatkit as ck  # noqa: E402

# The poses the synthetic scene was built from. Point-cloud frame, metres,
# x forward / y left / z up, position is the box centre, yaw about z.
#   name,      cx,    cy,   cz,   L,   W,   H,   yaw
SCENE = [
    ("ahead", 15.0, 0.0, 0.75, 4.5, 1.8, 1.5, 0.0),
    ("turned", 25.0, 6.0, 0.75, 4.5, 1.8, 1.5, math.radians(45.0)),
]


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pcd", required=True, help="the synthetic scene")
    p.add_argument("--host", default="http://localhost:8080")
    p.add_argument("--user", help="CVAT username; prompted for if omitted")
    p.add_argument("--name", help="task name; generated if omitted")
    p.add_argument("--half-scale", action="store_true",
                   help="send half extents instead of full, to test that reading")
    p.add_argument("--base-position", action="store_true",
                   help="send the box base instead of its centre, to test that reading")
    p.add_argument("--yaw-on-x", action="store_true",
                   help="put yaw on rx instead of rz, to test that reading")
    p.add_argument("--negate-yaw", action="store_true",
                   help="flip the sign of the yaw. Pair this with --only turned: "
                        "one box against one cluster leaves nothing to misread. "
                        "If the box still wraps the cluster the sign is negative; "
                        "if it crosses the cluster at a right angle the original "
                        "positive sign was correct.")
    p.add_argument("--only", metavar="NAME",
                   help="push just this one object (ahead or turned)")
    a = p.parse_args()

    if not ck.is_local_host(a.host):
        raise SystemExit("refusing to run against %s; local CVAT only." % a.host)
    if not os.path.isfile(a.pcd):
        raise SystemExit("no such point cloud: %s" % a.pcd)

    token = ck.token_for(a.host, a.user)
    name = a.name or ("localcheck3d %s" % time.strftime("%Y-%m-%d %H:%M"))
    labels = [n for n, *_ in SCENE]
    task_id = ck.create_task(a.host, token, name, labels, "cuboid")
    print("created task %d (%r), labels %s as type 'cuboid'"
          % (task_id, name, ", ".join(labels)), file=sys.stderr)

    ck.upload_task_data(a.host, token, task_id, os.path.abspath(a.pcd),
                        "application/octet-stream")
    meta = ck.wait_for_frames(a.host, token, task_id)
    print("frames ready: %d" % len(meta["frames"]), file=sys.stderr)

    jobs = ck.get(a.host, "/api/jobs?task_id=%d" % task_id, token)["results"]
    job_id = jobs[0]["id"]
    dim = ck.job_dimension(a.host, token, job_id)
    print("job %d, task dimension %s" % (job_id, dim), file=sys.stderr)
    if dim != "3d":
        print("WARNING: expected dimension '3d'. CVAT decides this from the "
              "uploaded data, so a 2d here means the .pcd was not recognised "
              "as a point cloud and nothing below is a valid test.",
              file=sys.stderr)

    lab = ck.label_ids(a.host, token, job_id)
    shapes = []
    for nm, cx, cy, cz, L, W, H, yaw in SCENE:
        if nm not in lab:
            continue
        if a.only and nm != a.only:
            continue
        if a.negate_yaw:
            yaw = -yaw
        pos = [cx, cy, cz - H / 2.0] if a.base_position else [cx, cy, cz]
        sc = [L / 2.0, W / 2.0, H / 2.0] if a.half_scale else [L, W, H]
        rot = [yaw, 0.0, 0.0] if a.yaw_on_x else [0.0, 0.0, yaw]
        shapes.append(ck.cuboid_3d(lab[nm], 0, pos, rot, sc))
        print("  %-7s position %s  rotation %s  scale %s"
              % (nm, [round(v, 2) for v in pos], [round(v, 3) for v in rot],
                 [round(v, 2) for v in sc]), file=sys.stderr)

    ck.push_shapes(a.host, token, job_id, shapes)
    print("pushed %d shape(s)" % len(shapes), file=sys.stderr)
    print("server says: %s" % json.dumps(ck.verify_push(a.host, token, job_id)),
          file=sys.stderr)
    print("", file=sys.stderr)
    print("WHAT TO LOOK FOR: each box should WRAP its cluster of points.",
          file=sys.stderr)
    print("  twice too big        -> scale is a half extent, rerun --half-scale",
          file=sys.stderr)
    print("  floating high by H/2 -> position is the base, rerun --base-position",
          file=sys.stderr)
    print("  'turned' square-on   -> yaw is not on z, rerun --yaw-on-x",
          file=sys.stderr)
    for line in ck.cleanup_hint(a.host, task_id):
        print("note: " + line, file=sys.stderr)
    print()
    print("%s/tasks/%d/jobs/%d" % (a.host.rstrip("/"), task_id, job_id))
    return 0


if __name__ == "__main__":
    sys.exit(main())
