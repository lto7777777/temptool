"""A second opinion on lidar3d's boxes: PointPillars (FPN), trained on nuScenes.

    model   PointPillars, pillar 0.25 m, SECOND backbone, FPN neck, anchor head
    weights mmdetection3d model zoo (OpenMMLab, Apache-2.0), file
            hv_pointpillars_fpn_sbn-all_4x8_2x_nus-3d_20210826_104936-fca299c1.pth,
            24,663,371 bytes; nuScenes val 39.71 mAP / 53.15 NDS as published
    data    trained on nuScenes, whose licence is non-commercial

Same data, a different design: CenterPoint (lidar3d.py) finds object centres
on a heat map; this regresses boxes from fixed anchors and keeps the best by
rotated-box NMS. Where the two agree, a box is less likely to be one model's
habit. Like lidar3d it is rebuilt from plain PyTorch layers named as in the
checkpoint, loaded with strict=True after a SHA-256 check, from a pickle
opened with weights_only=True.

Boxes come back in lidar3d.detect's format: centre (gravity centre), size
(length along the heading, width, height), yaw from the x axis
counter-clockwise, velocity, label from lidar3d.CLASSES' names.
"""
import hashlib
import math
import os

import numpy as np

import lidar3d

WEIGHTS = "hv_pointpillars_fpn_sbn-all_4x8_2x_nus-3d_20210826_104936-fca299c1.pth"
WEIGHTS_SHA256 = "fca299c162adb38c1094cb8cdd15315d53f3cd333646b7a8531e29d7ced97dbf"
WEIGHTS_URL = ("https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/"
               "hv_pointpillars_fpn_sbn-all_4x8_2x_nus-3d/" + WEIGHTS)
# The checkpoint's own class order (its meta.CLASSES), not lidar3d's.
CLASSES = ("car", "truck", "trailer", "bus", "construction_vehicle", "bicycle",
           "motorcycle", "pedestrian", "traffic_cone", "barrier")

# From the config stored in the checkpoint (hv_pointpillars_fpn_nus).
PC_RANGE = (-50.0, -50.0, -5.0, 50.0, 50.0, 3.0)
VOXEL = (0.25, 0.25, 8.0)
MAX_POINTS = 64
MAX_VOXELS = 40000                  # the test-time figure
GRID = 400
ANCHOR_SIZES = ((2.5981, 0.866, 1.0), (1.7321, 0.5774, 1.0), (1.0, 1.0, 1.0), (0.4, 0.4, 1.0))
ANCHOR_SCALES = (1, 2, 4)           # one per FPN level
ANCHOR_ROTATIONS = (0.0, 1.57)
ANCHOR_Z = -1.8
DIR_OFFSET = -0.7854
NMS_PRE = 1000
NMS_THR = 0.2
SCORE_THR = 0.05
MAX_NUM = 500


def build_model():
    """PointPillars as a torch module whose parameter names match the checkpoint."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    class VFELayer(nn.Module):
        def __init__(self, cin, cout, cat_max):
            super().__init__()
            self.cat_max = cat_max
            self.linear = nn.Linear(cin, cout, bias=False)
            self.norm = nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01)

        def forward(self, x):
            n = x.shape[1]
            x = self.norm(self.linear(x).permute(0, 2, 1)).permute(0, 2, 1)
            x = F.relu(x)
            agg = x.max(dim=1, keepdim=True)[0]
            if not self.cat_max:
                return agg.squeeze(1)
            return torch.cat([x, agg.repeat(1, n, 1)], dim=2)

    class HardVFE(nn.Module):
        def __init__(self):
            super().__init__()
            self.vfe_layers = nn.ModuleList([VFELayer(10, 64, True), VFELayer(128, 64, False)])

        def forward(self, voxels, counts, coords):
            vx, vy, vz = VOXEL
            pts = voxels[:, :, :4]
            mean = pts[:, :, :3].sum(dim=1, keepdim=True) / counts.type_as(pts).view(-1, 1, 1)
            cluster = pts[:, :, :3] - mean
            centre = torch.zeros_like(pts[:, :, :3])
            centre[:, :, 0] = pts[:, :, 0] - (coords[:, 2].type_as(pts).unsqueeze(1) * vx + vx / 2 + PC_RANGE[0])
            centre[:, :, 1] = pts[:, :, 1] - (coords[:, 1].type_as(pts).unsqueeze(1) * vy + vy / 2 + PC_RANGE[1])
            centre[:, :, 2] = pts[:, :, 2] - (coords[:, 0].type_as(pts).unsqueeze(1) * vz + vz / 2 + PC_RANGE[2])
            x = torch.cat([pts, cluster, centre], dim=-1)
            mask = torch.arange(x.shape[1], device=x.device)[None, :] < counts[:, None]
            x = x * mask.unsqueeze(-1).type_as(x)
            for layer in self.vfe_layers:
                x = layer(x)
            return x

    def block(cin, cout, n, stride):
        layers = [nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                  nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01), nn.ReLU()]
        for _ in range(n):
            layers += [nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                       nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01), nn.ReLU()]
        return nn.Sequential(*layers)

    class SECOND(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([block(64, 64, 3, 2), block(64, 128, 5, 2),
                                         block(128, 256, 5, 2)])

        def forward(self, x):
            out = []
            for b in self.blocks:
                x = b(x)
                out.append(x)
            return out

    class ConvModule(nn.Module):
        def __init__(self, cin, cout, k):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False)
            self.bn = nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01)

        def forward(self, x):
            return F.relu(self.bn(self.conv(x)))

    class FPN(nn.Module):
        def __init__(self):
            super().__init__()
            self.lateral_convs = nn.ModuleList([ConvModule(c, 256, 1) for c in (64, 128, 256)])
            self.fpn_convs = nn.ModuleList([ConvModule(256, 256, 3) for _ in range(3)])

        def forward(self, xs):
            lat = [conv(x) for conv, x in zip(self.lateral_convs, xs)]
            for i in range(len(lat) - 1, 0, -1):
                lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], size=lat[i - 1].shape[2:], mode="nearest")
            return [conv(x) for conv, x in zip(self.fpn_convs, lat)]

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            a = len(ANCHOR_SIZES) * len(ANCHOR_ROTATIONS)
            self.conv_cls = nn.Conv2d(256, a * len(CLASSES), 1)
            self.conv_reg = nn.Conv2d(256, a * 9, 1)
            self.conv_dir_cls = nn.Conv2d(256, a * 2, 1)

        def forward(self, feats):
            return [(self.conv_cls(f), self.conv_reg(f), self.conv_dir_cls(f)) for f in feats]

    class PointPillars(nn.Module):
        def __init__(self):
            super().__init__()
            self.pts_voxel_encoder = HardVFE()
            self.pts_backbone = SECOND()
            self.pts_neck = FPN()
            self.pts_bbox_head = Head()

        def forward(self, voxels, counts, coords):
            feats = self.pts_voxel_encoder(voxels, counts, coords)
            canvas = feats.new_zeros(64, GRID * GRID)
            canvas[:, coords[:, 1] * GRID + coords[:, 2]] = feats.t()
            x = canvas.view(1, 64, GRID, GRID)
            return self.pts_bbox_head(self.pts_neck(self.pts_backbone(x)))

    return PointPillars()


def load_model(path, device="cpu"):
    """The network with the checkpoint's weights, in eval mode. Refuses a file
    whose SHA-256 is not the published one; opens it with weights_only=True."""
    import torch
    if not os.path.exists(path):
        raise SystemExit("no PointPillars weights at %s. Fetch %s (24.7 MB) into the "
                         "models folder first." % (path, WEIGHTS_URL))
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != WEIGHTS_SHA256:
        raise SystemExit("%s is not the published checkpoint (SHA-256 %s, expected %s)"
                         % (path, h.hexdigest(), WEIGHTS_SHA256))
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model()
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.to(device).eval()


def anchors(size, scale):
    """(size*size*8, 9) anchors for one FPN level, in the head's order: y, x,
    then anchor size, then rotation. Mirrors AlignedAnchor3DRangeGenerator. Pure."""
    step = (PC_RANGE[3] - PC_RANGE[0]) / size
    centres = PC_RANGE[0] + step * (np.arange(size) + 0.5)
    out = np.zeros((size, size, len(ANCHOR_SIZES), len(ANCHOR_ROTATIONS), 9), np.float32)
    out[..., 0] = centres[None, :, None, None]           # x varies along the second axis
    out[..., 1] = centres[:, None, None, None]           # y along the first
    out[..., 2] = ANCHOR_Z
    out[..., 3:6] = (np.array(ANCHOR_SIZES, np.float32) * scale)[None, None, :, None, :]
    out[..., 6] = np.array(ANCHOR_ROTATIONS, np.float32)[None, None, None, :]
    return out.reshape(-1, 9)


def decode(anc, delta):
    """DeltaXYZWLHRBBoxCoder.decode: (x, y, z bottom, dx, dy, dz, yaw, vx, vy). Pure."""
    xa, ya, za, wa, la, ha, ra = (anc[:, i] for i in range(7))
    za = za + ha / 2
    diag = np.sqrt(la ** 2 + wa ** 2)
    hg = np.exp(delta[:, 5]) * ha
    return np.stack([delta[:, 0] * diag + xa, delta[:, 1] * diag + ya,
                     delta[:, 2] * ha + za - hg / 2, np.exp(delta[:, 3]) * wa,
                     np.exp(delta[:, 4]) * la, hg, delta[:, 6] + ra,
                     delta[:, 7] + anc[:, 7], delta[:, 8] + anc[:, 8]], axis=1)


def rotated_nms(boxes, scores, thr=NMS_THR):
    """Indices kept by greedy NMS on rotated BEV boxes ((x, y, dx, dy, yaw)
    rows), IoU above thr suppressed. Pure; shapely does the overlaps."""
    from shapely.geometry import Polygon
    n = len(boxes)
    if not n:
        return []
    polys = [Polygon(lidar3d.box_corners_xy(b[:2], b[2:4], b[4])) for b in boxes]
    area = np.array([p.area for p in polys])
    reach = 0.5 * np.hypot(boxes[:, 2], boxes[:, 3])
    gone = np.zeros(n, bool)
    keep = []
    for i in np.argsort(-scores, kind="stable"):
        if gone[i]:
            continue
        keep.append(int(i))
        d = np.hypot(boxes[:, 0] - boxes[i, 0], boxes[:, 1] - boxes[i, 1])
        for j in np.where(~gone & (d < reach + reach[i]))[0]:
            if j == i:
                continue
            inter = polys[i].intersection(polys[j]).area
            if inter / max(area[i] + area[j] - inter, 1e-9) > thr:
                gone[j] = True
    return keep


def detect(model, points, device="cpu", score_floor=SCORE_THR):
    """Boxes in one sweep, best first, in lidar3d.detect's format.

    The fourth feature is each point's AGE, not its intensity: the training
    pipeline's LoadPointsFromMultiSweeps keeps use_dim=[0, 1, 2, 4] (x, y, z,
    time) and drops intensity, which is why the encoder takes 4 values. One
    sweep goes in with age 0. Fed intensity instead, the network returned
    boxes 5 m tall sitting 8 m under the road (measured, 2026-11-25)."""
    import torch
    xyz = np.asarray(points, np.float32)
    pts = np.zeros((len(xyz), 4), np.float32)
    pts[:, :3] = xyz[:, :3]
    voxels, coords, counts = lidar3d.voxelize(pts, PC_RANGE, VOXEL, MAX_POINTS, MAX_VOXELS)
    if not len(voxels):
        return []
    with torch.no_grad():
        outs = model(torch.from_numpy(voxels).to(device), torch.from_numpy(counts).to(device),
                     torch.from_numpy(coords).to(device))
    boxes, scores, dirs = [], [], []
    for (cls, reg, dirc), scale in zip(outs, ANCHOR_SCALES):
        size = cls.shape[-1]
        s = cls[0].permute(1, 2, 0).reshape(-1, len(CLASSES)).sigmoid().cpu().numpy()
        r = reg[0].permute(1, 2, 0).reshape(-1, 9).cpu().numpy()
        d = dirc[0].permute(1, 2, 0).reshape(-1, 2).argmax(dim=1).cpu().numpy()
        a = anchors(size, scale)
        if len(s) > NMS_PRE:
            top = np.argsort(-s.max(axis=1), kind="stable")[:NMS_PRE]
            s, r, d, a = s[top], r[top], d[top], a[top]
        boxes.append(decode(a, r))
        scores.append(s)
        dirs.append(d)
    boxes, scores, dirs = np.concatenate(boxes), np.concatenate(scores), np.concatenate(dirs)
    found = []
    for c in range(len(CLASSES)):
        ok = np.where(scores[:, c] > max(score_floor, SCORE_THR))[0]
        if not len(ok):
            continue
        b = boxes[ok]
        for i in rotated_nms(b[:, [0, 1, 3, 4, 6]], scores[ok, c]):
            found.append((float(scores[ok[i], c]), c, b[i], int(dirs[ok[i]])))
    found.sort(key=lambda f: -f[0])
    out = []
    for score, c, b, dlabel in found[:MAX_NUM]:
        rot = b[6] - DIR_OFFSET
        rot = rot - math.floor(rot / math.pi) * math.pi + DIR_OFFSET + math.pi * dlabel
        out.append({"label": CLASSES[c], "score": score,
                    "centre": (float(b[0]), float(b[1]), float(b[2] + b[5] / 2)),
                    "size": (float(b[3]), float(b[4]), float(b[5])),
                    "yaw": float(math.atan2(math.sin(rot), math.cos(rot))),
                    "velocity": (float(b[7]), float(b[8]))})
    return out
