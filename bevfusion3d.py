"""3D boxes from one LiDAR sweep with the LiDAR-only branch of BEVFusion, for
lidar3d's --lidar-bevfusion (off by default).

    network voxel mean (at most 10 points per 0.075 x 0.075 x 0.2 m voxel) ->
            sparse 3D encoder (4 stages of residual submanifold blocks, three
            stride-2 sparse convolutions, 8x down) -> SECOND -> SECFPN (512
            channels, 180 x 180) -> TransFusion head: a class heat map picks 200
            object queries (local maxima), one transformer decoder layer refines
            them against the whole BEV map, six small heads predict centre
            offset, height, log size, (sin, cos) of yaw, velocity and class
    weights models/WEIGHTS: the published BEVFusion LiDAR checkpoint of
            mmdetection3d (Apache-2.0), fine-tuned here for 6 passes on single
            nuScenes sweeps (keyframes and the sweeps between them). nuScenes'
            licence is non-commercial. load_model refuses any other file by
            SHA-256 and opens it with weights_only=True, so nothing in it runs.

The layers are written out below and named exactly as in the checkpoint, so
load_state_dict(strict=True) stops on any missing or extra one. Only what
inference needs is here.

spconv is imported only inside build_model and require_spconv, and annotate.py
imports this module only when --lidar-bevfusion is given, so a Python without
spconv runs every other path of the tool as before.

Two conventions differ from lidar3d.py's CenterPoint:

  * the BEV map is laid out [x, y], not [y, x]: the sparse tensor's shape is
    (1440, 1440, 41) in x, y, z order and the dense map keeps x first.
  * the head predicts the box's gravity-centre height, which is what the
    tool's box dictionaries carry, so detect() returns it as predicted.

A box comes back as lidar3d.detect gives it, in the sweep's own frame (x right,
y forward, z up): label, score, centre (gravity centre), size (length along the
heading, width, height), yaw (radians from x, counter-clockwise) and velocity.
"""
import hashlib
import os

import numpy as np

import lidar3d

# The class order of the checkpoint; the same as lidar3d's, checked at import.
CLASSES = ("car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
           "motorcycle", "bicycle", "pedestrian", "traffic_cone")
assert CLASSES == tuple(lidar3d.CLASSES)

WEIGHTS = "bevfusion_lidar_0075voxel_1sweep_ft_nus_20261209-e1222505.pth"
WEIGHTS_SHA256 = "e12225053000babacfc4a73ce49ea7c37ce8b0f50951d2be79c389afc0e7c613"

# voxelization
PC_RANGE = (-54.0, -54.0, -5.0, 54.0, 54.0, 3.0)
VOXEL = (0.075, 0.075, 0.2)
MAX_POINTS = 10
MAX_VOXELS = 160000                 # the test-time figure
SPARSE_SHAPE = (1440, 1440, 41)     # x, y, z
# head
OUT_STRIDE = 8
FEAT = SPARSE_SHAPE[0] // OUT_STRIDE            # 180
NUM_PROPOSALS = 200
NMS_KERNEL = 3
NO_NMS_CLASSES = (8, 9)             # pedestrian, traffic_cone: every cell is its own maximum
HIDDEN = 128
POST_CENTER = (-61.2, -61.2, -10.0, 61.2, 61.2, 10.0)   # on the BOTTOM centre
SCORE_FLOOR = 0.0

SPCONV_HELP = ("--lidar-bevfusion needs spconv, which this Python cannot import (%s). Run the "
               "tool with the Python of a virtual environment that has it: python -m venv "
               "--system-site-packages .venv-spconv, then .venv-spconv/Scripts/python -m pip "
               "install spconv-cu124, then .venv-spconv/Scripts/python annotate.py ... "
               "(README, lidar3d). Nothing was written.")


def require_spconv():
    """Stop with one line naming the virtual-environment route when spconv
    cannot be imported. Returns None when it can."""
    try:
        import spconv.pytorch  # noqa: F401
    except Exception as e:          # ImportError, or a library that fails to load
        raise SystemExit(SPCONV_HELP % ("%s: %s" % (type(e).__name__, e)))


CUDA_HELP = ("--lidar-bevfusion needs a CUDA GPU: the sparse convolutions in this spconv build "
             "run on CUDA only (%s). Nothing was written.")


def require_cuda(device=None):
    """Stop with one line when the run has no CUDA device. With `device` given
    it must also be a CUDA one. torch must see at least one GPU: is_available()
    alone is not enough, since on Windows an empty CUDA_VISIBLE_DEVICES leaves
    it True with no device to run on. Returns None when it can run."""
    if device is not None and not str(device).startswith("cuda"):
        raise SystemExit(CUDA_HELP % ("device %s" % device))
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise SystemExit(CUDA_HELP % "torch sees no CUDA device")


def require_weights(path):
    """Stop with one line when the weights file is missing, before any login or
    download. The SHA-256 is checked later, when the file is loaded."""
    import os
    if not os.path.exists(path):
        raise SystemExit("--lidar-bevfusion: no weights at %s. Nothing was written." % path)


# --------------------------------------------------------------------------
# input
# --------------------------------------------------------------------------

def voxel_means(points, max_voxels=MAX_VOXELS):
    """(features (M, C) float32, coords (M, 3) int32 as x, y, z) of one cloud.
    Pure. lidar3d.voxelize groups the points (voxels numbered by first
    appearance, the first MAX_POINTS points of each kept) and gives the cells
    as z, y, x, turned round here; a voxel's feature is the mean of its points."""
    voxels, zyx, counts = lidar3d.voxelize(np.asarray(points, np.float32), PC_RANGE, VOXEL,
                                           MAX_POINTS, max_voxels)
    if not len(voxels):
        return np.zeros((0, voxels.shape[2]), np.float32), np.zeros((0, 3), np.int32)
    feats = voxels.sum(axis=1) / counts.astype(np.float32)[:, None]
    return feats.astype(np.float32), np.ascontiguousarray(zyx[:, ::-1]).astype(np.int32)


# --------------------------------------------------------------------------
# the network
# --------------------------------------------------------------------------

def build_model():
    """The network as a torch module whose parameter names match the checkpoint."""
    import spconv.pytorch as spconv
    import torch
    import torch.nn.functional as F
    from torch import nn

    def bn1(c):
        return nn.BatchNorm1d(c, eps=1e-3, momentum=0.01)

    def bn2(c):
        return nn.BatchNorm2d(c, eps=1e-3, momentum=0.01)

    class SparseBasicBlock(spconv.SparseModule):
        """Two 3x3x3 submanifold convolutions and the identity."""

        def __init__(self, c, key):
            super().__init__()
            self.conv1 = spconv.SubMConv3d(c, c, 3, padding=1, bias=False, indice_key=key)
            self.bn1 = bn1(c)
            self.conv2 = spconv.SubMConv3d(c, c, 3, padding=1, bias=False, indice_key=key)
            self.bn2 = bn1(c)

        def forward(self, x):
            identity = x.features
            out = self.conv1(x)
            out = out.replace_feature(F.relu(self.bn1(out.features)))
            out = self.conv2(out)
            out = out.replace_feature(self.bn2(out.features))
            return out.replace_feature(F.relu(out.features + identity))

    def sparse_conv(cin, cout, kernel, stride, padding, key):
        return spconv.SparseSequential(
            spconv.SparseConv3d(cin, cout, kernel, stride=stride, padding=padding, bias=False,
                                indice_key=key), bn1(cout), nn.ReLU(inplace=True))

    class SparseEncoder(nn.Module):
        """Channels (16, 16, 32), (32, 32, 64), (64, 64, 128), (128, 128): in every
        stage but the last, two residual blocks then a stride-2 sparse conv."""

        def __init__(self):
            super().__init__()
            self.conv_input = spconv.SparseSequential(
                spconv.SubMConv3d(5, 16, 3, padding=1, bias=False, indice_key="subm1"),
                bn1(16), nn.ReLU(inplace=True))
            self.encoder_layers = spconv.SparseSequential()
            stages = ((16, 32, 1), (32, 64, 1), (64, 128, (1, 1, 0)), (128, None, None))
            for i, (c, down, pad) in enumerate(stages):
                blocks = [SparseBasicBlock(c, "subm%d" % (i + 1)),
                          SparseBasicBlock(c, "subm%d" % (i + 1))]
                if down is not None:
                    blocks.append(sparse_conv(c, down, 3, 2, pad, "spconv%d" % (i + 1)))
                self.encoder_layers.add_module("encoder_layer%d" % (i + 1),
                                               spconv.SparseSequential(*blocks))
            self.conv_out = sparse_conv(128, 128, (1, 1, 3), (1, 1, 2), 0, "spconv_down2")

        def forward(self, feats, coords, batch_size):
            x = spconv.SparseConvTensor(feats, coords.int(), list(SPARSE_SHAPE), batch_size)
            x = self.conv_input(x)
            x = self.encoder_layers(x)
            x = self.conv_out(x).dense()                 # (B, 128, X 180, Y 180, Z 2)
            B, C, H, W, D = x.shape
            return x.permute(0, 1, 4, 2, 3).contiguous().view(B, C * D, H, W)

    class SECOND(nn.Module):
        def __init__(self):
            super().__init__()
            blocks = []
            for cin, cout, stride in ((256, 128, 1), (128, 256, 2)):
                layers = [nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                          bn2(cout), nn.ReLU(inplace=True)]
                for _ in range(5):
                    layers += [nn.Conv2d(cout, cout, 3, padding=1, bias=False), bn2(cout),
                               nn.ReLU(inplace=True)]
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
                nn.Sequential(nn.Conv2d(128, 256, 1, stride=1, bias=False), bn2(256),
                              nn.ReLU(inplace=True)),
                nn.Sequential(nn.ConvTranspose2d(256, 256, 2, stride=2, bias=False), bn2(256),
                              nn.ReLU(inplace=True))])

        def forward(self, xs):
            return torch.cat([d(x) for d, x in zip(self.deblocks, xs)], dim=1)

    class ConvBN(nn.Module):
        """conv (no bias), batch norm, relu."""

        def __init__(self, conv, norm):
            super().__init__()
            self.conv = conv
            self.bn = norm

        def forward(self, x):
            return torch.relu(self.bn(self.conv(x)))

    class Attention(nn.Module):
        """Positions added to query and key; the output added to the query as it
        came in, after a dropout (inactive in eval mode)."""

        def __init__(self, drop=0.1):
            super().__init__()
            self.attn = nn.MultiheadAttention(HIDDEN, 8, dropout=drop, batch_first=True)
            self.drop = nn.Dropout(drop)

        def forward(self, query, key, value, query_pos, key_pos):
            out = self.attn(query + query_pos, key + key_pos, value, need_weights=False)[0]
            return query + self.drop(out)

    class FFN(nn.Module):
        """Linear, ReLU, Dropout, Linear, Dropout, plus the identity. The dropout
        layers carry no weights but keep the checkpoint's layer numbering."""

        def __init__(self, drop=0.1):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Sequential(nn.Linear(HIDDEN, 256), nn.ReLU(inplace=True), nn.Dropout(drop)),
                nn.Linear(256, HIDDEN), nn.Dropout(drop))

        def forward(self, x):
            return x + self.layers(x)

    class PositionEncodingLearned(nn.Module):
        def __init__(self):
            super().__init__()
            self.position_embedding_head = nn.Sequential(
                nn.Conv1d(2, HIDDEN, 1), nn.BatchNorm1d(HIDDEN), nn.ReLU(inplace=True),
                nn.Conv1d(HIDDEN, HIDDEN, 1))

        def forward(self, xy):                      # (B, N, 2) -> (B, N, HIDDEN)
            return self.position_embedding_head(xy.transpose(1, 2).contiguous()).transpose(1, 2)

    class TransformerDecoderLayer(nn.Module):
        """Self-attention among the queries, cross-attention to the BEV map, FFN,
        a LayerNorm after each. The value of each attention carries its position."""

        def __init__(self):
            super().__init__()
            self.self_attn = Attention()
            self.cross_attn = Attention()
            self.ffn = FFN()
            self.norms = nn.ModuleList([nn.LayerNorm(HIDDEN) for _ in range(3)])
            self.self_posembed = PositionEncodingLearned()
            self.cross_posembed = PositionEncodingLearned()

        def forward(self, query, key, query_pos, key_pos):
            """query (B, C, P), key (B, C, HW), positions (B, P, 2) and (B, HW, 2)."""
            qp = self.self_posembed(query_pos)
            kp = self.cross_posembed(key_pos)
            q = query.transpose(1, 2)
            k = key.transpose(1, 2)
            q = self.norms[0](self.self_attn(q, q, q + qp, qp, qp))
            q = self.norms[1](self.cross_attn(q, k, k + kp, qp, kp))
            q = self.norms[2](self.ffn(q))
            return q.transpose(1, 2)

    class SeparateHead(nn.Module):
        """Per output: conv 128 -> 64 with batch norm and relu, then conv 64 -> n."""
        HEADS = (("center", 2), ("height", 1), ("dim", 3), ("rot", 2), ("vel", 2),
                 ("heatmap", len(CLASSES)))

        def __init__(self):
            super().__init__()
            for name, n in self.HEADS:
                setattr(self, name, nn.Sequential(
                    ConvBN(nn.Conv1d(HIDDEN, 64, 1, bias=False), nn.BatchNorm1d(64)),
                    nn.Conv1d(64, n, 1)))

        def forward(self, x):
            return {name: getattr(self, name)(x) for name, _ in self.HEADS}

    class TransFusionHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_conv = nn.Conv2d(512, HIDDEN, 3, padding=1)
            self.heatmap_head = nn.Sequential(
                ConvBN(nn.Conv2d(HIDDEN, HIDDEN, 3, padding=1, bias=False), nn.BatchNorm2d(HIDDEN)),
                nn.Conv2d(HIDDEN, len(CLASSES), 3, padding=1))
            self.class_encoding = nn.Conv1d(len(CLASSES), HIDDEN, 1)
            self.decoder = nn.ModuleList([TransformerDecoderLayer()])
            self.prediction_heads = nn.ModuleList([SeparateHead()])
            # cell (i, j) of the [x, y] map -> (i + 0.5, j + 0.5), flattened row-major
            ii, jj = torch.meshgrid(torch.arange(FEAT, dtype=torch.float32),
                                    torch.arange(FEAT, dtype=torch.float32), indexing="ij")
            self.register_buffer("bev_pos", torch.stack([ii + 0.5, jj + 0.5], dim=-1).view(1, -1, 2),
                                 persistent=False)

        def proposals(self, dense_heatmap):
            """The heat map with everything but local maxima zeroed, (B, 10, H * W).
            A cell survives when it equals the maximum of its 3 x 3 neighbourhood;
            the one-cell border never does. Pedestrians and traffic cones keep
            every cell, border included."""
            heat = dense_heatmap.detach().sigmoid()
            pad = NMS_KERNEL // 2
            local_max = torch.zeros_like(heat)
            local_max[:, :, pad:-pad, pad:-pad] = F.max_pool2d(heat, NMS_KERNEL, stride=1, padding=0)
            for c in NO_NMS_CLASSES:
                local_max[:, c] = heat[:, c]
            heat = heat * (heat == local_max)
            return heat.view(heat.shape[0], heat.shape[1], -1)

        def forward(self, x):
            B = x.shape[0]
            feat = self.shared_conv(x)
            flat = feat.view(B, HIDDEN, -1)                              # (B, C, H * W)
            bev_pos = self.bev_pos.expand(B, -1, -1)
            with torch.autocast("cuda", enabled=False):
                dense_heatmap = self.heatmap_head(feat.float())
            heat = self.proposals(dense_heatmap)
            hw = heat.shape[-1]
            top = heat.view(B, -1).argsort(dim=-1, descending=True)[:, :NUM_PROPOSALS]
            q_class, q_index = top // hw, top % hw
            query = flat.gather(2, q_index[:, None, :].expand(-1, HIDDEN, -1))
            one_hot = F.one_hot(q_class, num_classes=len(CLASSES)).permute(0, 2, 1)
            query = query + self.class_encoding(one_hot.to(query.dtype))
            query_pos = bev_pos.gather(1, q_index[:, :, None].expand(-1, -1, 2))
            query = self.decoder[0](query, flat, query_pos, bev_pos)
            out = self.prediction_heads[0](query)
            out["center"] = out["center"] + query_pos.permute(0, 2, 1)
            out["query_heatmap_score"] = heat.gather(
                2, q_index[:, None, :].expand(-1, len(CLASSES), -1))    # (B, 10, P)
            out["query_labels"] = q_class
            return out

    class BEVFusionLidar(nn.Module):
        def __init__(self):
            super().__init__()
            self.pts_middle_encoder = SparseEncoder()
            self.pts_backbone = SECOND()
            self.pts_neck = SECONDFPN()
            self.bbox_head = TransFusionHead()

        def forward(self, feats, coords, batch_size=1):
            """feats (M, 5) voxel means; coords (M, 4) int as batch, x, y, z."""
            x = self.pts_middle_encoder(feats, coords, batch_size)
            return self.bbox_head(self.pts_neck(self.pts_backbone(x)))

    return BEVFusionLidar()


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_model(path, device="cpu"):
    """The network with the weights in `path`, in eval mode. The file must be
    WEIGHTS by SHA-256; anything else is refused before it is opened as a
    checkpoint. It is then read with weights_only=True and loaded with
    strict=True. Without spconv, or on a device that is not a CUDA one, it
    stops first (require_spconv, require_cuda)."""
    require_spconv()
    require_cuda(device)
    if not os.path.exists(path):
        raise SystemExit("--lidar-bevfusion: no weights at %s (expected %s, SHA-256 %s...)"
                         % (path, WEIGHTS, WEIGHTS_SHA256[:12]))
    digest = sha256_of(path)
    if digest != WEIGHTS_SHA256:
        raise SystemExit("--lidar-bevfusion: %s has SHA-256 %s, not the %s... of %s; refusing "
                         "to load it" % (path, digest, WEIGHTS_SHA256[:12], WEIGHTS))
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model()
    model.load_state_dict(ck["state_dict"], strict=True)
    model.weights_sha256 = digest
    return model.to(device).eval()


# --------------------------------------------------------------------------
# decoding
# --------------------------------------------------------------------------

def decode(out, score_floor=SCORE_FLOOR):
    """Per sample of the batch: (boxes (N, 9) x, y, z_centre, l, w, h, yaw, vx,
    vy, scores (N,), class indices (N,)), best first, no NMS. A query's score is
    its own class's sigmoid from the prediction head times the heat-map value
    that proposed it; boxes whose bottom centre leaves POST_CENTER are dropped."""
    import torch
    import torch.nn.functional as F
    one_hot = F.one_hot(out["query_labels"], num_classes=len(CLASSES)).permute(0, 2, 1)
    score = out["heatmap"].float().sigmoid() * out["query_heatmap_score"].float() * one_hot
    scores, labels = score.max(dim=1)
    centre = out["center"].float()
    x = centre[:, 0] * OUT_STRIDE * VOXEL[0] + PC_RANGE[0]
    y = centre[:, 1] * OUT_STRIDE * VOXEL[1] + PC_RANGE[1]
    dim = out["dim"].float().exp()
    z = out["height"].float()[:, 0]
    rot = out["rot"].float()
    yaw = torch.atan2(rot[:, 0], rot[:, 1])
    vel = out["vel"].float()
    boxes = torch.stack([x, y, z, dim[:, 0], dim[:, 1], dim[:, 2], yaw, vel[:, 0], vel[:, 1]], dim=-1)
    bottom = torch.stack([x, y, z - dim[:, 2] * 0.5], dim=-1)
    lo = torch.tensor(POST_CENTER[:3], device=boxes.device)
    hi = torch.tensor(POST_CENTER[3:], device=boxes.device)
    ok = (bottom >= lo).all(-1) & (bottom <= hi).all(-1) & (scores > score_floor)
    found = []
    for b in range(boxes.shape[0]):
        bb, ss, ll = boxes[b][ok[b]], scores[b][ok[b]], labels[b][ok[b]]
        order = ss.argsort(descending=True)
        found.append((bb[order].cpu().numpy(), ss[order].cpu().numpy(), ll[order].cpu().numpy()))
    return found


def as_dicts(boxes, scores, cls):
    """lidar3d.detect's box dictionaries from decode()'s arrays. Pure."""
    return [{"label": CLASSES[int(c)], "score": float(s),
             "centre": (float(b[0]), float(b[1]), float(b[2])),
             "size": (float(b[3]), float(b[4]), float(b[5])),
             "yaw": float(b[6]), "velocity": (float(b[7]), float(b[8]))}
            for b, s, c in zip(boxes, scores, cls)]


def detect(model, points, device="cpu", score_floor=SCORE_FLOOR):
    """Boxes in one sweep, best first, as lidar3d.detect returns them.

    points is (N, 4) x, y, z, intensity in the sweep's own frame. The network
    takes a fifth feature, each point's age in seconds; one sweep goes in with
    age 0."""
    import torch
    pts = np.zeros((len(points), 5), np.float32)
    pts[:, :4] = np.asarray(points, np.float32)[:, :4]
    feats, xyz = voxel_means(pts)
    if not len(feats):
        return []
    coords = np.zeros((len(xyz), 4), np.int32)
    coords[:, 1:] = xyz
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        out = model(torch.from_numpy(feats).to(device), torch.from_numpy(coords).to(device), 1)
    return as_dicts(*decode(out, score_floor)[0])
