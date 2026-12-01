"""3D boxes from a LiDAR sweep: CenterPoint (pillars), trained on nuScenes.

The course's week-3 job is nuScenes data: a 32-beam LiDAR sweep per frame and
six camera pictures. A detector trained on that same dataset is the strongest
pre-annotation there is, so this module runs one:

    model   CenterPoint, pillar 0.2 m, SECOND backbone, SECFPN neck, circle NMS
    weights mmdetection3d model zoo (OpenMMLab, Apache-2.0), file
            centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus_
            20220811_031844-191a3822.pth, 24,154,629 bytes; nuScenes val
            48.70 mAP / 59.62 NDS as published (with 10 sweeps)
    data    trained on nuScenes, whose licence is non-commercial

Since 2026-12-01 the default is that checkpoint fine-tuned on ONE sweep, which is
what a CVAT frame carries (the published model learned from ten), on nuScenes'
keyframes plus the sweeps recorded between them, labelled by interpolating the
boxes of objects annotated on both neighbouring keyframes: file
centerpoint_02pillar_1sweep_ftsw_nus_20261201-c3bbccf5.pth, 24,107,454 bytes, made
locally by cuboid3d_eval/training/cp_train.py, so it cannot be downloaded. On the
held-out half of nuScenes val, one sweep, mAP went from 0.339 to 0.462, and through
this tool the correction cost fell 8.4% (cuboid3d_eval/training/N1-01A_results.md).
The default before it, fine-tuned on the keyframes alone (mAP 0.448, cost -6.8%),
is kept as WEIGHTS_FT_PREV. Both are derived from nuScenes data and carry the same
non-commercial licence. Where the default is missing, the earlier fine-tune or else
the published file is used instead (choose_weights).

mmdetection3d itself is not installed and cannot be on this Python (its CUDA
operators have no build for it), so the network is rebuilt here from plain
PyTorch layers, named exactly as in the checkpoint so the weights load with
strict=True: any missing or extra layer stops the load instead of running a
network that is quietly wrong. The two parts that are not layers, grouping the
points into pillars and the circle NMS, are written out below after
mmcv/mmdet3d's own code.

The checkpoint is a pickle. It is opened with torch.load(weights_only=True),
which refuses to run code, and its SHA-256 is checked first.

Coordinates are the sweep's own, nuScenes LIDAR_TOP: x right, y forward, z up.
A box comes back as its centre, full size (length along its heading, width,
height), yaw (radians, from the x axis, counter-clockwise, pointing where the
object's front is) and velocity.
"""
import hashlib
import math
import os

import numpy as np

CLASSES = ("car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
           "motorcycle", "bicycle", "pedestrian", "traffic_cone")
TASKS = (("car",), ("truck", "construction_vehicle"), ("bus", "trailer"), ("barrier",),
         ("motorcycle", "bicycle"), ("pedestrian", "traffic_cone"))
WEIGHTS = ("centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus_"
           "20220811_031844-191a3822.pth")
WEIGHTS_SHA256 = "191a38226d2ce990f26cc3f78c454310cc562d81d29e86d8ca8fa39c0a44215d"
WEIGHTS_URL = ("https://download.openmmlab.com/mmdetection3d/v1.0.0_models/centerpoint/"
               "centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus/" + WEIGHTS)
# The default since 2026-12-01 (see the module docstring): the published
# checkpoint fine-tuned on single sweeps, keyframes and the sweeps between them.
# Made here, so there is no URL for it.
WEIGHTS_FT = "centerpoint_02pillar_1sweep_ftsw_nus_20261201-c3bbccf5.pth"
WEIGHTS_FT_SHA256 = "c3bbccf51f84859d67d301e8a4c9b3830b519fd6d1f42f54d1127b8c0473519c"
# The default from 2026-11-30 to 2026-12-01, fine-tuned on the keyframes alone.
# Kept as the fallback: same score floors, and choose_weights takes it where
# WEIGHTS_FT is missing.
WEIGHTS_FT_PREV = "centerpoint_02pillar_1sweep_ft_nus_20261130-1119aa1e.pth"
WEIGHTS_FT_PREV_SHA256 = "1119aa1ecc257a269af13f8dfe3a2ef746c38dccb8644074a8e1a0d8b6ed1ac5"
# Every file load_model accepts, by SHA-256.
PINNED = {WEIGHTS_SHA256: WEIGHTS, WEIGHTS_FT_SHA256: WEIGHTS_FT,
          WEIGHTS_FT_PREV_SHA256: WEIGHTS_FT_PREV}

# From the model's config (centerpoint_pillar02_second_secfpn_nus.py and the
# 8xb4-cyclic-20e_nus-3d config it is built on).
PC_RANGE = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)
VOXEL = (0.2, 0.2, 8.0)
MAX_POINTS = 20
MAX_VOXELS = 40000                 # the test-time figure
OUT_STRIDE = 4
SCORE_FLOOR = 0.1                  # test_cfg score_threshold
TOP_K = 500
POST_CENTER = (-61.2, -61.2, -10.0, 61.2, 61.2, 10.0)
CIRCLE_RADIUS = (4, 12, 10, 1, 0.85, 0.175)   # per task; compared with a SQUARED distance
POST_MAX = 83


# --------------------------------------------------------------------------
# input
# --------------------------------------------------------------------------

_PCD_TYPES = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "<u1", ("U", 2): "<u2",
              ("U", 4): "<u4", ("I", 1): "<i1", ("I", 2): "<i2", ("I", 4): "<i4"}


def pcd_header(blob):
    """({KEY: [values]}, where the data starts) from the bytes of a .pcd file. Pure."""
    head, pos = {}, 0
    while True:
        end = blob.index(b"\n", pos)
        line = blob[pos:end].decode("ascii", "replace").strip()
        pos = end + 1
        if not line or line.startswith("#"):
            continue
        key, _, rest = line.partition(" ")
        head[key.upper()] = rest.split()
        if key.upper() == "DATA":
            return head, pos


def declared_points(blob):
    """How many points a .pcd file's header says it holds. Pure."""
    return int(pcd_header(blob)[0]["POINTS"][0])


def read_pcd(blob):
    """(N, 4) float32 x, y, z, intensity from the bytes of a .pcd file. Pure.

    Binary and ASCII PCD are read; a cloud without an intensity field gets 0.
    """
    head, pos = pcd_header(blob)
    fields = head["FIELDS"]
    sizes = [int(s) for s in head["SIZE"]]
    counts = [int(c) for c in head.get("COUNT", ["1"] * len(fields))]
    n = int(head["POINTS"][0])
    dtype = np.dtype([(f, _PCD_TYPES[(t, s)]) if c == 1 else (f, _PCD_TYPES[(t, s)], (c,))
                      for f, s, t, c in zip(fields, sizes, head["TYPE"], counts)])
    mode = head["DATA"][0].lower()
    if mode == "binary":
        arr = np.frombuffer(blob[pos:pos + n * dtype.itemsize], dtype=dtype, count=n)
    elif mode == "ascii":
        rows = np.loadtxt(blob[pos:].decode("ascii", "replace").splitlines(), ndmin=2)
        arr = np.zeros(n, dtype=dtype)
        for j, f in enumerate(fields):
            arr[f] = rows[:n, j]
    else:
        raise ValueError("PCD data %r is not supported (only binary and ascii)" % mode)
    out = np.zeros((n, 4), np.float32)
    for j, f in enumerate(("x", "y", "z")):
        out[:, j] = arr[f]
    if "intensity" in arr.dtype.names:
        out[:, 3] = arr["intensity"]
    return out[np.isfinite(out).all(axis=1)]


def voxelize(points, pc_range=PC_RANGE, voxel=VOXEL, max_points=MAX_POINTS,
             max_voxels=MAX_VOXELS):
    """Group points into pillars the way mmcv's hard voxelization does. Pure.

    points is (N, C). Returns (voxels (M, max_points, C), coords (M, 3) as
    z, y, x, counts (M,)). Pillars are numbered in the order their first
    point appears, each keeps its first max_points points, and pillars past
    max_voxels are dropped, all as in mmcv's deterministic CPU version.
    """
    pts = np.asarray(points, np.float32)
    lo = np.asarray(pc_range[:3], np.float32)
    size = np.asarray(voxel, np.float32)
    grid = np.round((np.asarray(pc_range[3:], np.float32) - lo) / size).astype(np.int64)
    c = np.floor((pts[:, :3] - lo) / size).astype(np.int64)
    ok = ((c >= 0) & (c < grid)).all(axis=1)
    pts, c = pts[ok], c[ok]
    if not len(pts):
        return (np.zeros((0, max_points, pts.shape[1]), np.float32),
                np.zeros((0, 3), np.int64), np.zeros((0,), np.int64))
    key = (c[:, 2] * grid[1] + c[:, 1]) * grid[0] + c[:, 0]
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    vid = rank[inverse]                                   # pillar number, by first appearance
    keep = vid < max_voxels
    pts, c, vid = pts[keep], c[keep], vid[keep]
    by = np.argsort(vid, kind="stable")                   # points grouped, in their own order
    starts = np.searchsorted(vid[by], np.arange(vid.max() + 1))
    slot = np.empty_like(vid)
    slot[by] = np.arange(len(by)) - starts[vid[by]]
    m = int(vid.max()) + 1
    voxels = np.zeros((m, max_points, pts.shape[1]), np.float32)
    counts = np.zeros((m,), np.int64)
    inside = slot < max_points
    voxels[vid[inside], slot[inside]] = pts[inside]
    np.add.at(counts, vid[inside], 1)
    coords = np.zeros((m, 3), np.int64)
    coords[vid, 0], coords[vid, 1], coords[vid, 2] = c[:, 2], c[:, 1], c[:, 0]
    return voxels, coords, counts


def circle_nms(xy_score, thresh, post_max=POST_MAX):
    """Indices kept by mmdet3d's circle NMS. Pure.

    xy_score is (N, 3): centre x, y and score. A box is dropped when a kept,
    higher-scoring box has its centre within sqrt(thresh): thresh is compared
    with the SQUARED distance, as in mmdet3d.
    """
    order = np.argsort(-xy_score[:, 2], kind="stable")
    gone = np.zeros(len(order), bool)
    keep = []
    for a, i in enumerate(order):
        if gone[i]:
            continue
        keep.append(int(i))
        rest = order[a + 1:]
        d = (xy_score[rest, 0] - xy_score[i, 0]) ** 2 + (xy_score[rest, 1] - xy_score[i, 1]) ** 2
        gone[rest[d <= thresh]] = True
    return keep[:post_max]


# --------------------------------------------------------------------------
# the network
# --------------------------------------------------------------------------

def build_model():
    """CenterPoint (pillar 0.2) as a torch module whose parameter names match
    the mmdetection3d checkpoint."""
    import torch
    from torch import nn

    def bn(c, eps):
        return nn.BatchNorm2d(c, eps=eps, momentum=0.01)

    class PFNLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(11, 64, bias=False)
            self.norm = nn.BatchNorm1d(64, eps=1e-3, momentum=0.01)

        def forward(self, x):
            x = self.linear(x)
            x = self.norm(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
            return torch.relu(x).max(dim=1)[0]

    class PillarFeatureNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.pfn_layers = nn.ModuleList([PFNLayer()])

        def forward(self, feats, counts, coords):
            # coords are (z, y, x); legacy=False centre offsets, as configured
            mean = feats[:, :, :3].sum(dim=1, keepdim=True) / counts.type_as(feats).view(-1, 1, 1)
            f_cluster = feats[:, :, :3] - mean
            f_center = torch.zeros_like(feats[:, :, :3])
            f_center[:, :, 0] = feats[:, :, 0] - (coords[:, 2].to(feats.dtype).unsqueeze(1)
                                                  * VOXEL[0] + VOXEL[0] / 2 + PC_RANGE[0])
            f_center[:, :, 1] = feats[:, :, 1] - (coords[:, 1].to(feats.dtype).unsqueeze(1)
                                                  * VOXEL[1] + VOXEL[1] / 2 + PC_RANGE[1])
            f_center[:, :, 2] = feats[:, :, 2] - (coords[:, 0].to(feats.dtype).unsqueeze(1)
                                                  * VOXEL[2] + VOXEL[2] / 2 + PC_RANGE[2])
            x = torch.cat([feats, f_cluster, f_center], dim=-1)
            mask = (torch.arange(x.shape[1], device=x.device).view(1, -1)
                    < counts.view(-1, 1)).unsqueeze(-1).type_as(x)
            return self.pfn_layers[0](x * mask)

    class SECOND(nn.Module):
        def __init__(self):
            super().__init__()
            blocks = []
            for cin, cout, n in ((64, 64, 3), (64, 128, 5), (128, 256, 5)):
                layers = [nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                          bn(cout, 1e-3), nn.ReLU(inplace=True)]
                for _ in range(n):
                    layers += [nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                               bn(cout, 1e-3), nn.ReLU(inplace=True)]
                blocks.append(nn.Sequential(*layers))
            self.blocks = nn.ModuleList(blocks)

        def forward(self, x):
            outs = []
            for b in self.blocks:
                x = b(x)
                outs.append(x)
            return outs

    class SECONDFPN(nn.Module):
        def __init__(self):
            super().__init__()
            self.deblocks = nn.ModuleList([
                nn.Sequential(nn.Conv2d(64, 128, 2, stride=2, bias=False), bn(128, 1e-3),
                              nn.ReLU(inplace=True)),
                nn.Sequential(nn.Conv2d(128, 128, 1, stride=1, bias=False), bn(128, 1e-3),
                              nn.ReLU(inplace=True)),
                nn.Sequential(nn.ConvTranspose2d(256, 128, 2, stride=2, bias=False),
                              bn(128, 1e-3), nn.ReLU(inplace=True))])

        def forward(self, xs):
            return torch.cat([d(x) for d, x in zip(self.deblocks, xs)], dim=1)

    class ConvModule(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
            self.bn = bn(cout, 1e-5)

        def forward(self, x):
            return torch.relu(self.bn(self.conv(x)))

    class SeparateHead(nn.Module):
        def __init__(self, n_cls):
            super().__init__()
            self.names = ("reg", "height", "dim", "rot", "vel", "heatmap")
            for name, out in zip(self.names, (2, 1, 3, 2, 2, n_cls)):
                setattr(self, name, nn.Sequential(ConvModule(64, 64),
                                                  nn.Conv2d(64, out, 3, padding=1, bias=True)))

        def forward(self, x):
            return {name: getattr(self, name)(x) for name in self.names}

    class CenterHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_conv = ConvModule(384, 64)
            self.task_heads = nn.ModuleList([SeparateHead(len(t)) for t in TASKS])

        def forward(self, x):
            x = self.shared_conv(x)
            return [h(x) for h in self.task_heads]

    class CenterPoint(nn.Module):
        def __init__(self):
            super().__init__()
            self.pts_voxel_encoder = PillarFeatureNet()
            self.pts_backbone = SECOND()
            self.pts_neck = SECONDFPN()
            self.pts_bbox_head = CenterHead()

        def forward(self, feats, counts, coords):
            pillars = self.pts_voxel_encoder(feats, counts, coords)
            nx = int(round((PC_RANGE[3] - PC_RANGE[0]) / VOXEL[0]))
            ny = int(round((PC_RANGE[4] - PC_RANGE[1]) / VOXEL[1]))
            canvas = torch.zeros(64, nx * ny, dtype=pillars.dtype, device=pillars.device)
            canvas[:, (coords[:, 1] * nx + coords[:, 2]).long()] = pillars.t()
            x = canvas.view(1, 64, ny, nx)
            return self.pts_bbox_head(self.pts_neck(self.pts_backbone(x)))

    return CenterPoint()


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def choose_weights(path):
    """The file to load for `path`, and a note when it is another one.

    The fine-tuned default (WEIGHTS_FT) is made locally and cannot be fetched,
    so where it is missing, the first of the earlier fine-tune (WEIGHTS_FT_PREV)
    and the published checkpoint that sits in the same folder is used instead,
    and the note says so. Any other path comes back unchanged, and load_model
    refuses what is wrong with it."""
    if os.path.basename(path) == WEIGHTS_FT and not os.path.exists(path):
        folder = os.path.dirname(path)
        for name, what in ((WEIGHTS_FT_PREV, "earlier fine-tuned"), (WEIGHTS, "published")):
            alt = os.path.join(folder, name)
            if os.path.exists(alt):
                return alt, ("%s is not in %s (it is made locally, not downloaded); using the "
                             "%s %s and its score floors" % (WEIGHTS_FT, folder or ".", what, name))
    return path, None


def load_model(path, device="cpu"):
    """The network with the checkpoint's weights, in eval mode.

    Refuses a file whose SHA-256 is not in PINNED (the published checkpoint and
    its two single-sweep fine-tunes), and opens the pickle with weights_only=True
    so nothing in it can run. The model carries the file's SHA-256 as
    weights_sha256, so the caller can use the score floors made for it
    (track3d.floors_for).
    """
    import torch
    if not os.path.exists(path):
        if os.path.basename(path) in (WEIGHTS_FT, WEIGHTS_FT_PREV):
            raise SystemExit("no LiDAR detector weights at %s. That file is made locally by "
                             "cuboid3d_eval/training/cp_train.py and cannot be downloaded; run "
                             "with --model models/%s for the published checkpoint (%s, 24.2 MB)."
                             % (path, WEIGHTS, WEIGHTS_URL))
        raise SystemExit("no LiDAR detector weights at %s. Fetch %s (24.2 MB) into the "
                         "models folder first." % (path, WEIGHTS_URL))
    digest = sha256_of(path)
    if digest not in PINNED:
        raise SystemExit("%s is not a known checkpoint (SHA-256 %s; expected the published "
                         "%s or a fine-tuned %s or %s)"
                         % (path, digest, WEIGHTS_SHA256, WEIGHTS_FT_SHA256,
                            WEIGHTS_FT_PREV_SHA256))
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model()
    model.load_state_dict(ck["state_dict"], strict=True)
    model.weights_sha256 = digest
    return model.to(device).eval()


# --------------------------------------------------------------------------
# decoding
# --------------------------------------------------------------------------

def decode_task(out, task_id, score_floor=SCORE_FLOOR):
    """Boxes from one task head's maps, as (N, 9) x, y, z_centre, l, w, h, yaw,
    vx, vy, with scores and class indices into CLASSES. Mirrors mmdet3d's
    CenterPointBBoxCoder.decode followed by circle NMS."""
    import torch
    heat = out["heatmap"][0].sigmoid()
    n_cls, H, W = heat.shape
    k = min(TOP_K, n_cls * H * W)
    scores, idx = torch.topk(heat.reshape(-1), k)
    cls = idx // (H * W)
    pos = idx % (H * W)
    ys, xs = (pos // W).float(), (pos % W).float()

    def at(name):
        m = out[name][0]
        return m.reshape(m.shape[0], -1)[:, pos].t()
    reg, hei, dim, rot, vel = at("reg"), at("height"), at("dim"), at("rot"), at("vel")
    x = (xs + reg[:, 0]) * OUT_STRIDE * VOXEL[0] + PC_RANGE[0]
    y = (ys + reg[:, 1]) * OUT_STRIDE * VOXEL[1] + PC_RANGE[1]
    yaw = torch.atan2(rot[:, 0], rot[:, 1])
    boxes = torch.cat([x[:, None], y[:, None], hei, dim.exp(), yaw[:, None], vel], dim=1)
    lo = torch.tensor(POST_CENTER[:3], device=boxes.device)
    hi = torch.tensor(POST_CENTER[3:], device=boxes.device)
    ok = (scores > score_floor) & (boxes[:, :3] >= lo).all(1) & (boxes[:, :3] <= hi).all(1)
    boxes, scores, cls = boxes[ok].cpu().numpy(), scores[ok].cpu().numpy(), cls[ok].cpu().numpy()
    keep = circle_nms(np.c_[boxes[:, :2], scores], CIRCLE_RADIUS[task_id])
    first = sum(len(t) for t in TASKS[:task_id])
    return boxes[keep], scores[keep], cls[keep] + first


def detect(model, points, device="cpu", score_floor=SCORE_FLOOR):
    """Boxes in one sweep: a list of dicts, best first.

    points is (N, 4) x, y, z, intensity in the sweep's own frame. The model
    was trained on ten sweeps whose fifth feature is each point's age; one
    sweep goes in with age 0, which is what its newest sweep had.
    """
    import torch
    pts = np.zeros((len(points), 5), np.float32)
    pts[:, :4] = np.asarray(points, np.float32)[:, :4]
    voxels, coords, counts = voxelize(pts)
    if not len(voxels):
        return []
    with torch.no_grad():
        outs = model(torch.from_numpy(voxels).to(device), torch.from_numpy(counts).to(device),
                     torch.from_numpy(coords).to(device))
        found = [decode_task(o, t, score_floor) for t, o in enumerate(outs)]
    out = []
    for boxes, scores, cls in found:
        for b, s, c in zip(boxes, scores, cls):
            out.append({"label": CLASSES[int(c)], "score": float(s),
                        "centre": (float(b[0]), float(b[1]), float(b[2])),
                        "size": (float(b[3]), float(b[4]), float(b[5])),
                        "yaw": float(b[6]), "velocity": (float(b[7]), float(b[8]))})
    out.sort(key=lambda d: -d["score"])
    return out


def box_corners_xy(centre, size, yaw):
    """The four footprint corners of a box, front-left first, counter-clockwise. Pure."""
    cx, cy = centre[0], centre[1]
    l, w = size[0] / 2.0, size[1] / 2.0
    c, s = math.cos(yaw), math.sin(yaw)
    return [(cx + c * dx - s * dy, cy + s * dx + c * dy)
            for dx, dy in ((l, w), (-l, w), (-l, -w), (l, -w))]
