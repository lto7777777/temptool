"""Claude looks at the camera picture of each 3D track: is it real, and what is it.

lidar3d --lidar-review. For each track the tool would write: the frame in the
middle of its detected boxes, the camera that looks at it, the box drawn on
that picture and a crop around it. Claude answers in a fixed schema: "real",
"not_real" or "unclear", and which of the guideline's 8 classes it is. Then:

    not_real                       the track is not written
    real, another of the 8 classes the track takes that class
    real, same class / unclear     written as it was

MEASURED on job 2801 (2026-11-25), 92 tracks judged by eye beforehand,
$0.78 for all 92: of the 48 judged real, Claude called 47 real and 1
unclear, none not_real; of the 30 judged wrong, 23 not_real, 3 unclear and 4
real (it accepts a real car next to a phantom box, since it is told the
drawing may be off). On the 47 reviewed tracks the tool writes, the rule above
drops the "car" in the trees that both LiDAR models pass, corrects a pickup
called Car to Truck and a sign trailer called Car to Trailer, and drops no
judged-real track.

The drawing is APPROXIMATE: a CVAT point-cloud job carries no camera
calibration, so the cameras are placed at nuScenes' mount angles with a
typical focal length; boxes land a few degrees to one side. The prompt says so.

What leaves the machine: one JPEG crop per track (at most 800 px), sent to
Anthropic's API. The key comes from ANTHROPIC_API_KEY or a prompt that does
not echo it, and is never printed or written. Model claude-opus-5-5 at
effort medium, with server-side refusal fallbacks.
"""
import base64
import getpass
import io
import math
import os
from typing import Literal

import numpy as np

import lidar3d

# The camera review is an ADD-ON: the tool installs and runs without it, and
# whoever turns it on brings their own key (asked for at a prompt that does not
# echo it, unless they keep one in their own ANTHROPIC_API_KEY). No key ships
# with the tool.
ADDON_MISSING = ("--lidar-review is an optional add-on and it is not installed here. Install it "
                 "with:  pip install -r requirements-review.txt  (then run again; it asks for "
                 "your own API key). Without the flag, lidar3d runs as usual.")
MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4.0, 20.0          # $ per million tokens (pricing table cached 2026-11-03)
LABELS = ("Car", "Truck", "Trailer", "Bus", "Construction_vehicle", "Pedestrian", "Two_wheels",
          "Barrier")
# camera: (mount yaw in degrees, positive to the right of straight ahead, focal px, cx, cy)
CAMS = {"CAM_FRONT": (0.0, 1266.0, 816.0, 491.0), "CAM_FRONT_RIGHT": (55.0, 1260.0, 808.0, 495.0),
        "CAM_FRONT_LEFT": (-55.0, 1260.0, 808.0, 495.0), "CAM_BACK": (180.0, 809.0, 829.0, 482.0),
        "CAM_BACK_RIGHT": (110.0, 1260.0, 808.0, 495.0), "CAM_BACK_LEFT": (-110.0, 1260.0, 808.0, 495.0)}

SYSTEM = """You review 3D boxes that a LiDAR detector proposed on a self-driving dataset (nuScenes).
You see one camera picture with the proposed box drawn on it in cyan, and the class the detector gave it.

The drawing is APPROXIMATE: there is no camera calibration, so the box can sit a few degrees to the side of
the object it belongs to (about 1-2 m at 30 m) and slightly too high or low. Judge the object nearest the
box whose size fits the box, not only what is inside the cyan lines.

Answer:
- verdict "real" if a real object of a class below is there; "not_real" if there is nothing there or only
  something outside these classes (a tree, a pole, a sign, a building, a fence, a traffic cone); "unclear"
  if you cannot tell (too far, too dark, hidden, or the box is off the picture).
- label: which class it is, by these definitions, or "none" when not real:
  Car: carries mainly people (sedan, hatchback, wagon, van, minivan, SUV, jeep, taxi, police car). A pickup
    is NOT a Car.
  Truck: carries mainly goods (pickup, lorry, dump truck, semi-tractor, cargo van).
  Trailer: towed by a vehicle (a trailer, a towed generator, a container chassis).
  Bus: a bus or coach.
  Construction_vehicle: excavator, backhoe, crane, roller, bulldozer, cement mixer.
  Pedestrian: a person walking or standing (not one riding a bicycle or motorcycle).
  Two_wheels: a bicycle or motorcycle, ridden or parked.
  Barrier: a temporary barrier placed to redirect traffic: concrete jersey barriers, metal or plastic
    barricades, water-filled barriers (often at construction sites). A permanent wall or fence is not.
- reason: one short sentence on what you see."""


def corners3d(x, y, z, size, yaw):
    """The 8 corners of a box (centre x, y, z; length, width, height; yaw). Pure."""
    l, w, h = size
    return np.array([(cx, cy, z + dz) for dz in (-h / 2, h / 2)
                     for cx, cy in lidar3d.box_corners_xy((x, y), (l, w), yaw)])


def project(cam, pts):
    """Pixel coordinates and depth of LiDAR-frame points in one camera. Pure.
    The sensor frame is nuScenes LIDAR_TOP: x right, y forward, z up."""
    phi, f, cx, cy = CAMS[cam]
    a = math.radians(phi)
    zc = np.array([math.sin(a), math.cos(a), 0.0])
    xc = np.array([math.cos(a), -math.sin(a), 0.0])
    yc = np.array([0.0, 0.0, -1.0])
    p = np.asarray(pts, float) - np.array([0.0, 0.0, -0.3])
    depth = p @ zc
    return np.c_[f * (p @ xc) / depth + cx, f * (p @ yc) / depth + cy], depth


def best_cam(x, y):
    """The camera whose mount angle is nearest the direction of (x, y). Pure."""
    ang = math.degrees(math.atan2(x, y))
    return min(CAMS, key=lambda c: abs(((ang - CAMS[c][0]) + 180) % 360 - 180))


def crop(jpeg, cam, box):
    """A JPEG of the camera picture with the box drawn and cropped round it,
    at most 800 px on its long side. box = (x, y, z, size, yaw)."""
    from PIL import Image, ImageDraw
    im = Image.open(io.BytesIO(jpeg)).convert("RGB")
    uv, depth = project(cam, corners3d(*box))
    if (depth > 0.5).all():
        d = ImageDraw.Draw(im)
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                     (0, 4), (1, 5), (2, 6), (3, 7)):
            d.line([tuple(uv[i]), tuple(uv[j])], fill=(0, 255, 255), width=3)
        u0, v0 = uv.min(0)
        u1, v1 = uv.max(0)
        pad = max(u1 - u0, v1 - v0) * 0.8 + 80
        area = [int(max(0, u0 - pad)), int(max(0, v0 - pad)), int(min(im.width, u1 + pad)),
                int(min(im.height, v1 + pad))]
        if area[2] - area[0] > 40 and area[3] - area[1] > 40:
            im = im.crop(area)
    s = min(1.0, 800.0 / max(im.size))
    if s < 1.0:
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def decide(verdict, label, current):
    """What the review does to a track: ("drop", None), ("relabel", label) or
    ("keep", None). Pure."""
    if verdict == "not_real":
        return "drop", None
    if verdict == "real" and label in LABELS and label != current:
        return "relabel", label
    return "keep", None


def cost(tokens_in, tokens_out):
    """Dollars for that many tokens at MODEL's price. Pure."""
    return tokens_in * PRICE_IN / 1e6 + tokens_out * PRICE_OUT / 1e6


class Reviewer(object):
    """One API client for a run; counts tokens as it goes."""

    def __init__(self):
        try:
            import anthropic
            from pydantic import BaseModel
        except ImportError:
            raise SystemExit(ADDON_MISSING)

        class Verdict(BaseModel):
            verdict: Literal["real", "not_real", "unclear"]
            label: Literal["Car", "Truck", "Trailer", "Bus", "Construction_vehicle", "Pedestrian",
                           "Two_wheels", "Barrier", "none"]
            reason: str
        self.Verdict = Verdict
        key = os.environ.get("ANTHROPIC_API_KEY") or getpass.getpass("Anthropic API key (not echoed): ")
        self.client = anthropic.Anthropic(api_key=key)
        self.tokens_in = self.tokens_out = self.calls = 0

    def ask(self, jpeg, label, cam, dist):
        """{verdict, label, reason} for one crop; verdict "refused" when Claude declines."""
        msg = self.client.beta.messages.parse(
            model=MODEL, max_tokens=4000, system=SYSTEM,
            output_config={"effort": "medium"}, output_format=self.Verdict,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.standard_b64encode(jpeg).decode("ascii")}},
                {"type": "text", "text": "Detector class: %s. Camera: %s. Distance from the car: %.0f m."
                                         % (label, cam, dist)}]}])
        self.calls += 1
        self.tokens_in += msg.usage.input_tokens
        self.tokens_out += msg.usage.output_tokens
        if msg.stop_reason == "refusal" or msg.parsed_output is None:
            return {"verdict": "refused", "label": "none", "reason": ""}
        return msg.parsed_output.model_dump()
