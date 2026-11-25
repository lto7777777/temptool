"""Shared CVAT client for the auto-annotation tools.

Everything here is annotation-type agnostic: logging in, listing and loading
frames, the data policy, building shapes, pushing them back and clearing them
again. The per-task model work lives in annotate.py.

Extracted from autoseg.py after it had been proven against job 1020, so the
awkward facts it encodes were learned the hard way:

  * CVAT renders application/vnd.cvat+json. Asking for application/json
    gets a 406 on every endpoint.
  * A student role gets 403 on export (GET .../annotations?format=...) but
    200 on PATCH .../annotations?action=create. Writing works, exporting
    does not. They are separate permissions.
  * Frames must not be cached off a remote host: the cohort rule is that
    data stays on the platform.
"""
import getpass
import hashlib
import io as _io
import json
import os
import sys
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

CVAT_JSON = "application/vnd.cvat+json"
LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]", "::1")


# --------------------------------------------------------------------------
# auth
# --------------------------------------------------------------------------

def interactive_token(host, username=None):
    """Swap username+password for a token, held in memory only.

    getpass keeps the password off the screen, off disk and out of shell
    history. The token lives for this process and is never written down.
    """
    user = username or input("CVAT username: ").strip()
    pw = getpass.getpass("CVAT %s password (not echoed): " % user)
    body = json.dumps({"username": user, "password": pw}).encode("utf-8")
    req = urllib.request.Request(
        host.rstrip("/") + "/api/auth/login", data=body, method="POST",
        headers={"Content-Type": "application/json", "Accept": CVAT_JSON})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            key = json.load(r).get("key")
    except urllib.error.HTTPError as e:
        raise SystemExit("login failed: HTTP %s" % e.code)
    if not key:
        raise SystemExit("login succeeded but returned no token")
    return key


def token_for(host, username=None):
    return os.environ.get("CVAT_TOKEN") or interactive_token(host, username)


# --------------------------------------------------------------------------
# transport
# --------------------------------------------------------------------------

def get(host, path, token, binary=False):
    req = urllib.request.Request(
        host.rstrip("/") + path,
        headers={"Authorization": "Token " + token,
                 "Accept": "*/*" if binary else CVAT_JSON})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read() if binary else json.load(r)


def patch(host, path, token, payload):
    """JSON PATCH, with the server's rejection reason kept on failure.

    get() deliberately does NOT do this. wait_for_frames and job_dimension
    both poll it and catch HTTPError to decide whether to keep waiting, so
    turning its failures into SystemExit would break them.
    """
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        host.rstrip("/") + path, data=data, method="PATCH",
        headers={"Authorization": "Token " + token,
                 "Content-Type": "application/json", "Accept": CVAT_JSON})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit("PATCH %s failed: %s" % (path, http_detail(e)))


def http_detail(err):
    """The server's explanation for an HTTPError, or a bare status line.

    urllib raises HTTPError carrying the response body, and that body is where
    CVAT puts the reason a request was rejected. Letting the exception print
    itself throws it away and leaves 'HTTP Error 400: Bad Request', which says
    nothing about which field was wrong.
    """
    # Deliberately broad, and this is the one place it is right. This function
    # runs while another failure is already being reported, so if it raises it
    # replaces a real error with a confusing secondary one. Narrowing it would
    # risk exactly what it exists to prevent. test_geometry feeds it hostile
    # objects to prove it cannot raise.
    try:
        body = err.read().decode("utf-8", "replace").strip()
    except Exception:                                    # noqa: BLE001
        body = ""
    if len(body) > 600:
        body = body[:600] + "..."
    return "HTTP %s %s%s" % (getattr(err, "code", "?"),
                             getattr(err, "reason", ""),
                             (": " + body) if body else "")


def post(host, path, token, payload):
    """JSON POST, with the server's rejection reason kept on failure."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        host.rstrip("/") + path, data=data, method="POST",
        headers={"Authorization": "Token " + token,
                 "Content-Type": "application/json", "Accept": CVAT_JSON})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit("POST %s failed: %s" % (path, http_detail(e)))


# --------------------------------------------------------------------------
# data policy
# --------------------------------------------------------------------------

def is_local_host(host):
    netloc = host.split("//", 1)[-1].split("/", 1)[0].split(":")[0]
    return netloc in LOCAL_HOSTS or netloc.endswith(".localhost")


def enforce_data_policy(host, cache, out, allow_copy, preview=None):
    """Refuse to put a remote platform's data on this machine.

    Against your own local CVAT nothing is restricted. Against any other host
    pixels and derived annotations stay on the server: use push. The opt-out
    is deliberate and has to be typed. A preview picture is both at once, the
    platform's pixels with annotations drawn on them, so it is refused too;
    a preview window (--show) writes nothing and is not.
    """
    if is_local_host(host) or allow_copy:
        return
    bad = []
    if cache:
        bad.append("--cache would copy images from %s onto this machine" % host)
    if out:
        bad.append("--out would write annotations derived from %s onto this machine" % host)
    if preview:
        bad.append("--preview would write pictures of %s's frames onto this machine "
                   "(--show displays them without writing anything)" % host)
    if not bad:
        return
    for b in bad:
        print("REFUSED: " + b, file=sys.stderr)
    print("", file=sys.stderr)
    print("%s is not a local host, so its data stays on it." % host, file=sys.stderr)
    print("Use --push to send results straight back to the platform.", file=sys.stderr)
    print("If your programme does permit a local copy, pass --allow-local-copy.", file=sys.stderr)
    raise SystemExit(2)


# --------------------------------------------------------------------------
# frames
# --------------------------------------------------------------------------

def job_frame_numbers(meta):
    """The CVAT frame number of each frame a job's data/meta lists, in order. Pure.

    CVAT numbers frames across the whole TASK, so a job that is not the first
    part of its task does not start at 0. Measured on the course server,
    2026-11-18: job 1819 is frames 30-59 of task 442; asking it for frame 0
    answers 400 "Incorrect requested frame number: 0", frame 30 answers with
    the image, and its reference shapes sit on frames 31-56. A ground-truth
    job lists only its included_frames, and a "step=N" frame filter spaces
    the frames N apart.
    """
    n = len(meta.get("frames") or [])
    included = meta.get("included_frames")
    if included:
        return [int(x) for x in included][:n]
    start = int(meta.get("start_frame") or 0)
    step = 1
    rule = (meta.get("frame_filter") or "").strip()
    if rule.startswith("step="):
        try:
            step = max(int(rule.split("=", 1)[1]), 1)
        except ValueError:
            step = 1
    return [start + i * step for i in range(n)]


def fetch_frames(host, token, job_id, quality="compressed", cache_dir=None):
    """List a job's frames. Pixels load on demand and, by default, never hit disk.

    Each frame keeps a 0-based "index", which is what every adapter, the
    tracker and the validators count in, and its CVAT frame "number", which is
    what the server reads and writes. to_job_frames turns one into the other
    on the way out. Frames the job marks deleted are left out.
    """
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    meta = get(host, "/api/jobs/%d/data/meta" % job_id, token)
    deleted = {int(x) for x in meta.get("deleted_frames") or []}
    out = []
    for f, number in zip(meta.get("frames", []), job_frame_numbers(meta)):
        if number in deleted:
            continue
        def loader(num=number):
            dest = os.path.join(cache_dir, "%06d.jpg" % num) if cache_dir else None
            if dest and os.path.exists(dest):
                return Image.open(dest).convert("RGB")
            blob = get(host,
                       "/api/jobs/%d/data?type=frame&quality=%s&number=%d"
                       % (job_id, quality, num), token, binary=True)
            if dest:
                with open(dest, "wb") as fh:
                    fh.write(blob)
            return Image.open(_io.BytesIO(blob)).convert("RGB")
        out.append({"index": len(out), "number": number, "name": f["name"],
                    "width": f["width"], "height": f["height"], "load": loader})
    return out


def fetch_clouds(host, token, job_id, cache_dir=None):
    """List a 3D job's frames; each one's .pcd bytes load on demand, by default
    into memory only. The same frame dicts as fetch_frames, with "points" (the
    point count CVAT lists for the frame) in place of a width and height.

    A point-cloud job hands its files out in chunks: zip files of .pcd files in
    frame order, chunk_size frames each, numbered from the job's first frame
    (/api/jobs/<id>/data?type=chunk&quality=original&index=K). Measured on job
    2801, CVAT 2.76.0, 2026-11-23: one chunk of 40 files named 000000.pcd to
    000039.pcd, 26 MB. Checked only on a job that starts at its task's first
    frame. A chunk is fetched once, the first time one of its frames loads,
    and kept in memory for the rest; a chunk whose file count is not the
    number of frames it should hold is refused, because then nothing says
    which file is which frame.
    """
    import zipfile
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    meta = get(host, "/api/jobs/%d/data/meta" % job_id, token)
    listed = meta.get("frames") or []
    numbers = job_frame_numbers(meta)
    deleted = {int(x) for x in meta.get("deleted_frames") or []}
    size = max(int(meta.get("chunk_size") or len(listed) or 1), 1)
    chunks = {}

    def member(pos):
        k = pos // size
        if k not in chunks:
            blob = get(host, "/api/jobs/%d/data?type=chunk&quality=original&index=%d"
                       % (job_id, k), token, binary=True)
            zf = zipfile.ZipFile(_io.BytesIO(blob))
            names = sorted(m.filename for m in zf.infolist() if not m.is_dir())
            want = min(size, len(listed) - k * size)
            if len(names) != want:
                raise ValueError("chunk %d of job %d holds %d file(s) where %d frame(s) "
                                 "belong; the frames cannot be matched to the files"
                                 % (k, job_id, len(names), want))
            chunks[k] = (zf, names)
        zf, names = chunks[k]
        return zf.read(names[pos % size])

    out = []
    for pos, (f, number) in enumerate(zip(listed, numbers)):
        if number in deleted:
            continue

        def loader(p=pos, num=number):
            dest = os.path.join(cache_dir, "%06d.pcd" % num) if cache_dir else None
            if dest and os.path.exists(dest):
                with open(dest, "rb") as fh:
                    return fh.read()
            blob = member(p)
            if dest:
                with open(dest, "wb") as fh:
                    fh.write(blob)
            return blob

        def pictures(num=number):
            """{camera: JPEG bytes} for this frame's attached pictures, in memory
            only (never cached: they are the platform's data). Measured on job
            2801: one zip of six, CAM_FRONT.jpg ... CAM_BACK_RIGHT.jpg, 2.3 MB."""
            blob = get(host, "/api/jobs/%d/data?type=context_image&quality=original&number=%d"
                       % (job_id, num), token, binary=True)
            zf = zipfile.ZipFile(_io.BytesIO(blob))
            return {os.path.splitext(os.path.basename(m.filename))[0]: zf.read(m)
                    for m in zf.infolist() if not m.is_dir()}
        out.append({"index": len(out), "number": number, "name": f.get("name", ""),
                    "points": f.get("width"), "load": loader,
                    "pictures": pictures if f.get("has_related_context") else None})
    return out


def frame_number(frame):
    """The frame's number as CVAT shows it; a local image's is its index."""
    return frame.get("number", frame["index"])


def to_job_frames(items, frames):
    """Shapes or tracks with every frame index turned into the job's CVAT frame
    number. Pure: returns copies and leaves the input alone.

    Covers a shape's own frame, a skeleton's elements, and a track's start
    frame and every shape inside it. An index that is not one of the job's
    frames is refused rather than guessed, because a guessed frame number is
    a shape on somebody else's job.
    """
    fmap = {f["index"]: frame_number(f) for f in frames}

    def num(i):
        if i not in fmap:
            raise ValueError("frame index %r is not one of this job's %d frames"
                             % (i, len(fmap)))
        return fmap[i]

    def one(item):
        c = dict(item)
        if "frame" in c:
            c["frame"] = num(c["frame"])
        if c.get("elements"):
            c["elements"] = [dict(e, frame=num(e["frame"])) if "frame" in e else dict(e)
                             for e in c["elements"]]
        if c.get("shapes"):
            c["shapes"] = [one(s) for s in c["shapes"]]
        return c
    return [one(it) for it in items]


IMAGE_EXTS = (".jpg", ".jpeg", ".png")


class BadInput(ValueError):
    """The folder or files a run was pointed at cannot be used.

    A ValueError, not SystemExit, so a caller with its own way of reporting
    (the Day 11 page, the guided mode) can catch it; the command line turns
    it into a one-line exit.
    """


def open_rgb(path):
    """A local image as upright 8-bit RGB, the way a viewer and CVAT show it.

    Plain convert("RGB") gets two things wrong for this tool. A phone stores
    a portrait photo sideways with an EXIF note saying which way is up;
    viewers honour the note, so a model fed the stored pixels sees people
    lying down. And a 16-bit image converts by clipping, which turns it
    white: measured 2026-11-21, a 16-bit copy of a street photo gave 0 boxes
    where the 8-bit one gave 11. Such an image is rescaled so that its own
    brightest value becomes white, which also suits the 10 and 12-bit data
    that 16-bit files often carry.
    """
    from PIL import ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
            arr = np.asarray(im, dtype=np.float32)
            top = float(arr.max()) if arr.size else 0.0
            if top > 255.0:
                arr = arr * (255.0 / top)
            im = Image.fromarray(np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8))
        return im.convert("RGB")


PROBE_THREADS = 4


def _probe(path):
    """The size open_rgb gives for a file, or the exception it raised."""
    try:
        return open_rgb(path).size
    except Exception as e:          # PIL raises several unrelated types for a bad file
        return e


def local_frames(image_dir):
    """Frames from a folder of images, in name order.

    A folder that is missing or holds no images raises BadInput with one line
    that says so; before 2026-11-21 the first was a traceback and the second
    a run that reported "0 shapes over 0 frames" and exited 0. A file that
    cannot be read as an image is skipped and named, because one bad download
    should not cost the other forty frames, and the frames that remain are
    numbered without a gap.

    Finding that out means decoding every file once here, through open_rgb,
    so a frame's width and height are the size of the very pixels its loader
    returns, and a file cut short is caught before any model has run. Four
    files at a time: on the 73 fixture images that took 0.4 to 0.6 s, against
    1.3 to 1.6 s one by one (measured 2026-11-21).
    """
    if not os.path.isdir(image_dir):
        raise BadInput("no such folder: %s" % image_dir)
    names = sorted(n for n in os.listdir(image_dir) if n.lower().endswith(IMAGE_EXTS))
    if not names:
        raise BadInput("no images (%s) in %s" % (" ".join(IMAGE_EXTS), image_dir))
    paths = [os.path.join(image_dir, n) for n in names]
    if len(paths) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(PROBE_THREADS, len(paths))) as pool:
            sizes = list(pool.map(_probe, paths))        # map keeps the name order
    else:
        sizes = [_probe(paths[0])]
    out, bad = [], []
    for n, p, size in zip(names, paths, sizes):
        if isinstance(size, Exception):
            bad.append("%s (%s)" % (n, type(size).__name__))
            continue
        out.append({"index": len(out), "name": n, "width": size[0], "height": size[1],
                    "load": (lambda q=p: open_rgb(q))})
    if bad:
        print("skipped %d file(s) that could not be read as images: %s"
              % (len(bad), ", ".join(bad)), file=sys.stderr)
    if not out:
        raise BadInput("none of the %d image file(s) in %s could be read"
                       % (len(names), image_dir))
    return out


def local_clouds(folder):
    """Frames from a folder of .pcd point clouds, in name order, for a 3D task
    run offline. Each frame's loader returns the file's bytes. A folder that is
    missing or holds no .pcd file raises BadInput.

    The names matter: lidar3d cuts the frames into sequences by them, so a
    copy of a course job should keep its files' own names
    (G07-M1-A-000001.pcd ...), not frame numbers.
    """
    if not os.path.isdir(folder):
        raise BadInput("no such folder: %s" % folder)
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(".pcd"))
    if not names:
        raise BadInput("no point clouds (.pcd) in %s" % folder)

    def loader(path):
        with open(path, "rb") as fh:
            return fh.read()
    return [{"index": i, "name": n, "points": None,
             "load": (lambda q=os.path.join(folder, n): loader(q))}
            for i, n in enumerate(names)]


def safe_console(streams=None):
    """Make printing a name the console cannot encode harmless.

    When output is piped or redirected on Windows, stdout is cp1252 and a
    print of a Vietnamese file name raises UnicodeEncodeError, which ends the
    run on its own progress line. stderr already escapes such characters;
    this gives stdout the same behaviour. A stream that cannot be
    reconfigured is left alone.
    """
    for s in (streams if streams is not None else (sys.stdout, sys.stderr)):
        try:
            s.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError, OSError):
            pass


# --------------------------------------------------------------------------
# labels and shapes
# --------------------------------------------------------------------------

def label_ids(host, token, job_id):
    res = get(host, "/api/labels?job_id=%d&page_size=500" % job_id, token)
    return {l["name"]: l["id"] for l in res.get("results", [])}


def label_info(host, token, job_id):
    """Full label records, so a caller can see type and skeleton sublabels."""
    res = get(host, "/api/labels?job_id=%d&page_size=500" % job_id, token)
    return res.get("results", [])


# --------------------------------------------------------------------------
# creating a task
#
# Only the check harnesses need these: the adapters annotate jobs that already
# exist. They live here rather than in one of the harnesses because both of
# them need the same three steps and had grown their own near-identical copies.
# --------------------------------------------------------------------------

def build_labels(names, label_type):
    """Label records for a new task, one per name, each a distinct colour.

    Pure, so it is the part worth testing: the POST that follows is a single
    call whose behaviour belongs to the server.
    """
    out = []
    for i, n in enumerate(sorted(names)):
        out.append({"name": n, "type": label_type, "attributes": [],
                    "color": "#%02x%02x%02x" % (((i * 97) % 200) + 40,
                                                ((i * 53) % 200) + 40,
                                                ((i * 29) % 200) + 40)})
    return out


def create_task(host, token, name, label_names, label_type, labels=None):
    """Make an empty task and return its id. Data is uploaded separately.

    `labels` takes a prebuilt label list and ignores label_names/label_type.
    A skeleton label cannot be built by build_labels: it carries sublabels
    and an SVG template rather than being one flat record.
    """
    if labels is None:
        if not label_names:
            raise ValueError("a task needs at least one label")
        labels = build_labels(label_names, label_type)
    if not labels:
        raise ValueError("a task needs at least one label")
    res = post(host, "/api/tasks", token, {"name": name, "labels": labels})
    return res["id"]


def rle_encode(flat):
    """Run lengths for a flat 0/1 sequence, in CVAT's convention.

    The sequence ALWAYS starts with a run of zeros, so a mask whose first
    pixel is set gets a leading zero-length run. That is not a quirk to
    tidy away: the decoder reads runs as alternating off/on starting at off,
    and dropping the empty first run inverts the entire mask.

    Taken from CVAT's own MaskConverter.rle
    (dataset_manager/formats/transformations.py), not reinvented.
    """
    out, prev, run = [], 0, 0
    for v in flat:
        v = 1 if v else 0
        if v == prev:
            run += 1
        else:
            out.append(run)
            prev, run = v, 1
    out.append(run)
    return out


def rle_decode(points, strict=True):
    """A CVAT mask back to a (bool array, left, top). The encoder's oracle.

    This exists to be the independent check on rle_encode: encode a mask,
    decode it, compare pixel for pixel. Without a decoder the encoder can
    only be tested against itself, which proves nothing, and a wrong mask is
    not something CVAT refuses -- it draws it, in the wrong place.
    """
    if len(points) < 5:
        raise ValueError("a mask needs at least one run plus four bounds, "
                         "got %d value(s)" % len(points))
    left, top, right, bottom = (int(v) for v in points[-4:])
    if right < left or bottom < top:
        raise ValueError("mask bounds are inside out: (%d, %d) to (%d, %d)"
                         % (left, top, right, bottom))
    w, h = right - left + 1, bottom - top + 1
    runs = [int(v) for v in points[:-4]]
    if strict and sum(runs) != w * h:
        raise ValueError(
            "mask runs sum to %d but its %dx%d box holds %d pixel(s). The "
            "runs and the bounds disagree, so the mask would land in the "
            "wrong place" % (sum(runs), w, h, w * h))
    flat = np.zeros(w * h, dtype=bool)
    pos, value = 0, False
    for run in runs:
        if value and run:
            flat[pos:pos + run] = True
        pos += run
        value = not value
    # Row-major over the tight crop. CVAT proves this itself by handing the
    # data to COCO's COLUMN-major decoder with the size swapped to (w, h)
    # and transposing afterwards.
    return flat.reshape(h, w), left, top


def mask_bbox(binary):
    """(left, top, right, bottom), inclusive, of the set pixels. None if empty."""
    arr = np.asarray(binary).astype(bool)
    rows = np.flatnonzero(arr.any(axis=1))
    cols = np.flatnonzero(arr.any(axis=0))
    if not len(rows) or not len(cols):
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])


def mask_shape(label_id, frame, binary, z_order=0):
    """A CVAT mask shape from a full-frame boolean array.

    points = [run lengths over the tight crop] + [left, top, right, bottom],
    the bounds INCLUSIVE. Cropping is not an optimisation: CVAT reads the
    runs as covering exactly the box, so the two have to agree exactly.
    """
    arr = np.asarray(binary).astype(bool)
    if arr.ndim != 2:
        raise ValueError("a mask needs a 2-D array, got shape %r" % (arr.shape,))
    box = mask_bbox(arr)
    if box is None:
        raise ValueError("this mask has no set pixels, so there is no shape "
                         "to draw and no box to put it in")
    left, top, right, bottom = box
    tight = arr[top:bottom + 1, left:right + 1]
    runs = rle_encode(tight.reshape(-1))
    return _shape(label_id, frame, "mask",
                  [float(v) for v in runs]
                  + [float(left), float(top), float(right), float(bottom)],
                  z_order=z_order)


def skeleton_svg(joints, edges, positions):
    """The SVG template CVAT stores for a skeleton label.

    Format taken from CVAT's own fixture
    (dataset_manager/tests/assets/tasks.json), not invented: a <line> per
    edge carrying data-node-from / data-node-to, then a <circle> per joint
    carrying data-node-id and data-label-name. Edges are written FIRST so
    they draw underneath the nodes.

    THE NAMES ARE THE JOIN. CVAT rewrites data-label-name="nose" into
    data-label-id="<id>" once it has created the sublabels
    (serializers.py, create_labels), so the template refers to joints by
    name and nothing here needs an id that does not exist yet.

    Coordinates are a template space of roughly 0..100, used only to draw
    the little figure in the label editor. They have nothing to do with
    image pixels.
    """
    parts = []
    for a, b in edges:
        (x1, y1), (x2, y2) = positions[a], positions[b]
        parts.append(
            '<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="black" '
            'data-type="edge" data-node-from="%d" stroke-width="0.5" '
            'data-node-to="%d"></line>' % (x1, y1, x2, y2, a + 1, b + 1))
    for i, name in enumerate(joints):
        x, y = positions[i]
        parts.append(
            '<circle r="1.5" stroke="black" fill="#b3b3b3" cx="%g" cy="%g" '
            'stroke-width="0.1" data-type="element node" data-element-id="%d" '
            'data-node-id="%d" data-label-name="%s"></circle>'
            % (x, y, i + 1, i + 1, name))
    return "".join(parts)


def skeleton_label(name, joints, edges, positions, color="#32b7fa"):
    """One skeleton label: a parent, a sublabel per joint, and the template."""
    if len(positions) != len(joints):
        raise ValueError("%d joint(s) but %d position(s)"
                         % (len(joints), len(positions)))
    for a, b in edges:
        if not (0 <= a < len(joints) and 0 <= b < len(joints)):
            raise ValueError("edge (%r, %r) is outside the %d joints"
                             % (a, b, len(joints)))
    return {"name": name, "type": "skeleton", "color": color,
            "attributes": [],
            "sublabels": [{"name": j, "type": "points", "attributes": []}
                          for j in joints],
            "svg": skeleton_svg(joints, edges, positions)}


def skeleton_element(label_id, frame, x, y, outside=False, occluded=False):
    """One joint of a skeleton: a points shape bound to its own sublabel.

    `outside` is how a joint the model could not see is recorded. A skeleton
    keeps every element whatever happens, because the elements are what tie
    the shape to its sublabels; a missing joint is marked absent rather than
    dropped, and dropping it instead changes which joint is which.
    """
    return {"type": "points", "label_id": int(label_id), "frame": int(frame),
            "points": [float(x), float(y)], "occluded": bool(occluded),
            "outside": bool(outside), "z_order": 0, "rotation": 0.0,
            "group": 0, "source": "auto", "attributes": []}


def skeleton(label_id, frame, elements):
    """A skeleton shape: no geometry of its own, one element per joint."""
    if not elements:
        raise ValueError("a skeleton needs at least one element")
    return {"type": "skeleton", "label_id": int(label_id), "frame": int(frame),
            "points": [], "occluded": False, "outside": False, "z_order": 0,
            "rotation": 0.0, "group": 0, "source": "auto", "attributes": [],
            "elements": list(elements)}


def skeleton_label_ids(host, token, job_id, name):
    """(parent label id, {joint name: sublabel id}) for a skeleton label.

    The labels endpoint returns top-level labels with their sublabels nested,
    so a sublabel id cannot be found by name alone: two skeletons in one task
    can both have a joint called 'nose'.
    """
    res = get(host, "/api/labels?job_id=%d&page_size=500" % job_id, token)
    for l in res.get("results", []):
        if l["name"] == name and l.get("type") == "skeleton":
            subs = {s["name"]: s["id"] for s in l.get("sublabels", [])}
            return l["id"], subs
    raise SystemExit("job %d has no skeleton label called %r. Labels here: %s"
                     % (job_id, name,
                        ", ".join(sorted(l["name"] for l
                                         in res.get("results", [])))))


def align_sublabels(subs, names):
    """{wanted point name: sublabel id} for a skeleton label. Pure.

    Two layouts turn up in real jobs and only the first was ever handled:

      named     the sublabels are called nose, left_eye, ... and a lookup by
                name is exact and order-free.
      numbered  the sublabels are called 1..17 (course task 409) or 0..49
                (task 480). A lookup by name finds nothing, so the mapping
                can only be positional, and the numbers must then be sorted
                AS NUMBERS: as text "10" sorts before "2", which quietly
                turns a wrist into an eye.

    Refuses rather than guessing when the job is neither. A skeleton whose
    joints are in the wrong order still has every point on a real joint, so
    nothing looks wrong on screen while OKS scores it near zero.
    """
    names = list(names)
    if names and all(n in subs for n in names):
        return {n: subs[n] for n in names}
    numbered = bool(subs) and all(str(s).strip().isdigit() for s in subs)
    if numbered and len(subs) == len(names):
        order = sorted(subs, key=lambda s: int(str(s).strip()))
        return {n: subs[order[i]] for i, n in enumerate(names)}
    raise ValueError(
        "cannot match %d wanted point(s) to %d sublabel(s). Wanted: %s. "
        "The job has: %s"
        % (len(names), len(subs), ", ".join(map(str, names)),
           ", ".join(sorted(map(str, subs)))))


def annotated_frames(host, token, job_id):
    """Which frames of a job already hold an annotation.

    Reference shapes the course imports (source="file") and work drawn by hand
    look identical to a pre-annotation run, which happily writes a second copy
    of every object on top and leaves someone to delete them by hand.
    """
    ann = get(host, "/api/jobs/%d/annotations" % job_id, token)
    busy = {s["frame"] for s in ann.get("shapes") or [] if "frame" in s}
    busy |= {t["frame"] for t in ann.get("tags") or [] if "frame" in t}
    for tr in ann.get("tracks") or []:
        busy |= {s["frame"] for s in tr.get("shapes") or [] if "frame" in s}
    return busy


def upload_task_files(host, token, task_id, paths):
    """Attach several files to a task in one request. CVAT infers 2d or 3d.

    THE FRAME ORDER IS THE SORTED ORDER OF THE FILE NAMES, not the order they
    are passed here: sorting_method is lexicographical. That is safe for
    f000.png..f019.png and quietly wrong for 1.png..20.png, which sorts as
    1, 10, 11, ..., 2, 20, 3. For a per-frame task that only mislabels which
    frame is which; for a TRACK it scrambles the motion the tracker was
    reasoning about, and nothing anywhere reports it.

    requests is imported here rather than at the top of the module so the
    adapters, which never upload anything, keep working without it.
    """
    import mimetypes
    import requests
    if not paths:
        raise ValueError("no files to upload")
    handles, files = [], {}
    try:
        for i, p in enumerate(paths):
            fh = open(p, "rb")
            handles.append(fh)
            ctype = mimetypes.guess_type(p)[0] or "application/octet-stream"
            files["client_files[%d]" % i] = (os.path.basename(p), fh, ctype)
        r = requests.post(
            host.rstrip("/") + "/api/tasks/%d/data" % task_id,
            headers={"Authorization": "Token " + token, "Accept": CVAT_JSON},
            data={"image_quality": 100, "use_zip_chunks": "true",
                  "use_cache": "true", "sorting_method": "lexicographical"},
            files=files, timeout=1800)
    finally:
        for fh in handles:
            fh.close()
    if r.status_code >= 400:
        raise SystemExit("upload of %d file(s) to task %d failed: HTTP %s: %s"
                         % (len(paths), task_id, r.status_code, r.text[:600]))
    return r


def upload_task_data(host, token, task_id, path, content_type):
    """Attach one file to a task. Kept for the single-file callers."""
    return upload_task_files(host, token, task_id, [path])


def verify_tracks(host, token, job_id):
    """Read TRACKS back from the server rather than trusting our own log.

    verify_push counts shapes, so on a job holding only tracks it reports
    zero and looks like a failed push. Worse the other way round: a track
    posted into the shapes array would make verify_push report a healthy
    number while the job has no identities in it at all.
    """
    ann = get(host, "/api/jobs/%d/annotations" % job_id, token)
    tracks = ann.get("tracks", [])
    frames, terminated, spans = set(), 0, []
    by_label = {}
    for t in tracks:
        shp = t.get("shapes", [])
        fr = [s["frame"] for s in shp]
        frames.update(fr)
        if shp and shp[-1].get("outside"):
            terminated += 1
        if fr:
            spans.append(max(fr) - min(fr) + 1)
        by_label[t.get("label_id")] = by_label.get(t.get("label_id"), 0) + 1
    return {"tracks": len(tracks),
            "tracked_shapes": sum(len(t.get("shapes", [])) for t in tracks),
            "loose_shapes": len(ann.get("shapes", [])),
            "frames_covered": len(frames),
            "terminated": terminated,
            "spans": sorted(spans, reverse=True)[:12],
            "by_label_id": by_label}


def cleanup_hint(host, task_id):
    """What to do with the task a check harness just created. Pure.

    Every localcheck run leaves a task behind, and nothing used to say so, so
    they pile up unnoticed in whoever's local CVAT.

    There is deliberately NO --cleanup flag that deletes it. Deleting a task
    removes its data and annotations, and a tool that makes that one keystroke
    away is a design decision its owner should approve before it exists rather
    than discover afterwards. Saying clearly what was created, and how to
    remove it, solves the part that was actually broken: not knowing.
    """
    return [
        "this run created task %d and left it there." % task_id,
        "check harness tasks are named 'localcheck...', so they are easy to"
        " find together at %s/tasks" % host.rstrip("/"),
        "remove one from the CVAT UI: open the task, Actions, Delete.",
    ]


def wait_for_frames(host, token, task_id, timeout_s=600, poll_s=3.0):
    """Block until the task has frames. A file CVAT cannot parse ends here."""
    import time
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            meta = get(host, "/api/tasks/%d/data/meta" % task_id, token)
            if meta.get("frames"):
                return meta
        except urllib.error.HTTPError as e:
            last = http_detail(e)
        except urllib.error.URLError as e:
            last = str(e.reason)
        time.sleep(poll_s)
    raise SystemExit("task %d never produced frames within %gs (last: %s). "
                     "A file CVAT cannot parse fails exactly like this."
                     % (task_id, timeout_s, last))


def job_dimension(host, token, job_id):
    """'2d', '3d', or None if it cannot be determined.

    This exists for one reason. CVAT uses a single shape type named 'cuboid'
    for two incompatible 16-float layouts: eight projected image corners in a
    2D task, and (position, rotation, scale, seven zeros) in a 3D point-cloud
    task. Nothing in the API rejects the wrong one. Send image corners to a 3D
    job and the server stores them happily, reading pixel coordinates as metres
    and placing the box far outside the scene. The write succeeds, so there is
    no error for anyone to notice.

    Returns None rather than raising. A caller should treat 'unknown' as a loud
    warning, never as permission.
    """
    try:
        job = get(host, "/api/jobs/%d" % job_id, token)
        # The job record carries the dimension itself. Reading it from the
        # task instead failed for every worker account: GET /api/tasks/<id>
        # answers 403 to the worker role (course server, 2026-11-17/18).
        if job.get("dimension"):
            return job["dimension"]
        task_id = job.get("task_id")
        if task_id is None:
            return None
        return get(host, "/api/tasks/%d" % task_id, token).get("dimension")
    except (OSError, ValueError, KeyError, TypeError) as e:
        # Narrow on purpose. Catching everything here would swallow a bug in
        # this file as well: a NameError or an AttributeError would return
        # None, which the caller downgrades to a warning, and the run would
        # continue against a job whose dimension was never actually checked.
        # OSError covers URLError and HTTPError and socket timeouts; ValueError
        # covers a JSON body that will not parse; KeyError and TypeError cover
        # a response whose shape has changed.
        print("could not read the dimension of job %d: %s"
              % (job_id, type(e).__name__), file=sys.stderr)
        return None


def dimension_verdict(dim, task_name, shape, task_dim="2d"):
    """Why this task must not be written to a job of this dimension, or None.

    Pure, so the rule can be tested without a server. dim is the job's: '2d',
    '3d', or None when it could not be read. task_dim is what the task writes
    (the registry's "dimension", '2d' when it says nothing).

    Every 2D adapter writes image geometry, the cuboid3d one included: it
    emits CVAT's eight-projected-corner layout, not the 3D position/rotation/
    scale one. The hazard is that the server does not object. It reads image
    pixel coordinates as metres and places the shape far outside the scene,
    and the write succeeds, so nobody finds out until someone opens the job.
    The one 3D task (lidar3d) is the mirror image: its metres would be read
    as pixels on a 2D job, and it reads its input as point clouds, so it runs
    only where the job is known to be 3D. An unknown dimension stops it here
    rather than at a warning, since nothing it could read would be a cloud.
    """
    if task_dim == "3d":
        if dim == "3d":
            return None
        if dim is None:
            return ("task %r writes 3D point-cloud cuboids and could not confirm "
                    "that this job is a 3D one." % task_name)
        return ("task %r writes 3D point-cloud cuboids (x,y,z, rx,ry,rz, sx,sy,sz) "
                "and reads point clouds, but this is a %s job." % (task_name, dim))
    if dim != "3d":
        return None
    if shape == "cuboid":
        return ("task %r emits the 2D image-cuboid layout (x0,y0..x7,y7), but "
                "a 3D point-cloud job needs (x,y,z, rx,ry,rz, sx,sy,sz, 0*7). "
                "--task lidar3d writes that layout from the job's LiDAR."
                % task_name)
    return ("task %r emits %s, which is 2D image geometry, but this is a 3D "
            "point-cloud job." % (task_name, shape))


def _shape(label_id, frame, stype, flat_points, **kw):
    s = {"type": stype, "label_id": label_id, "frame": frame,
         "points": [float(v) for v in flat_points], "group": 0,
         "source": "auto", "occluded": False, "outside": False,
         "z_order": 0, "rotation": 0.0, "attributes": [], "elements": []}
    s.update(kw)
    return s


def polygon(label_id, frame, pts):
    """pts: iterable of (x, y)."""
    flat = []
    for x, y in pts:
        flat.extend([x, y])
    return _shape(label_id, frame, "polygon", flat)


def rectangle(label_id, frame, x1, y1, x2, y2, **kw):
    return _shape(label_id, frame, "rectangle", [x1, y1, x2, y2], **kw)


def polyline(label_id, frame, pts):
    flat = []
    for x, y in pts:
        flat.extend([x, y])
    return _shape(label_id, frame, "polyline", flat)


def points(label_id, frame, pts):
    flat = []
    for x, y in pts:
        flat.extend([x, y])
    return _shape(label_id, frame, "points", flat)


def cuboid(label_id, frame, pts8):
    """pts8: eight (x, y) image-space corners in CVAT's own cuboid order.

    CVAT has ONE shape type named 'cuboid' carrying TWO incompatible 16-float
    layouts, chosen by the dimension of the task, which is easy to miss:

      2D image task : (x0, y0, ... x7, y7)    eight projected corners
                      -- cvat/apps/engine/models.py, ShapeType.CUBOID
      3D point cloud: (x, y, z, rx, ry, rz, sx, sy, sz, then seven zeros)
                      -- cvat/apps/dataset_manager/bindings.py, cuboid_3d

    This builder writes the 2D image layout. A 3D point-cloud job needs the
    other one and would silently accept these numbers as a position far from
    the scene, so do not reuse it there.

    Corner order, from cvat-canvas/src/typescript/cuboid.ts: the four vertical
    edges are fl=[0,1], fr=[2,3], dr=[4,5], dl=[6,7], and index 0 of an edge is
    the TOP point.
    """
    if len(pts8) != 8:
        raise ValueError("a cuboid needs exactly 8 corners, got %d" % len(pts8))
    flat = []
    for x, y in pts8:
        flat.extend([x, y])
    return _shape(label_id, frame, "cuboid", flat)


def cuboid_3d(label_id, frame, position, rotation, scale):
    """A cuboid for a 3D POINT-CLOUD job. NOT interchangeable with cuboid().

    Same shape type, completely different 16 floats. Layout verified in CVAT
    source in both directions:

      write  cvat/apps/dataset_manager/bindings.py:2540
             points = (*position, *rotation, *scale, 0, 0, 0, 0, 0, 0, 0)
      read   the same file at :2328
             position, rotation, scale = points[0:3], points[3:6], points[6:9]

    position, rotation and scale are each three numbers, in the point cloud's
    own coordinate frame. The trailing seven zeros are reserved.

    The layout is what the source fixes. What the three triples MEAN it does
    not say, so that was settled by experiment: a synthetic cloud holding
    box-shaped point clusters at poses chosen in advance, pushed to a real
    CVAT 2.74.1 3D job and looked at (task 18, job 17).

      scale    FULL extent along each axis, not a half extent. CVAT's own size
               fields read a scale of [4.5, 1.8, 1.5] back as length 4.5,
               width 1.8, height 1.5, which is what the cluster was built to.
      position the box CENTRE, not its base. The Side and Front projections
               put the points vertically centred in the box; a base-referenced
               position would sit half a height out.
      rotation radians per axis, with rotation[2] an in-plane yaw, POSITIVE
               sense, right-handed about z. Settled by pushing the negated
               value on its own against a cluster built at +45 degrees
               (task 19): the -45 box lands across the cluster at a right
               angle rather than around it, so no sign flip is wanted. For
               contrast the +45 box fills cleanly in all three projections.
    """
    return _shape(label_id, frame, "cuboid", cuboid_3d_points(position, rotation, scale))


def cuboid_3d_points(position, rotation, scale):
    """The 16 floats of a 3D point-cloud cuboid, for a shape or a tracked
    shape: position, rotation, scale, seven zeros. See cuboid_3d. Pure."""
    for name, v in (("position", position), ("rotation", rotation),
                    ("scale", scale)):
        if len(v) != 3:
            raise ValueError("%s needs 3 numbers, got %d" % (name, len(v)))
    return ([float(v) for v in position] + [float(v) for v in rotation]
            + [float(v) for v in scale] + [0.0] * 7)


# --------------------------------------------------------------------------
# write / clear
# --------------------------------------------------------------------------

# How many flat floats each shape type needs. A pair is (minimum, exact):
# exact None means "at least minimum, and an even count".
POINT_COUNTS = {
    "rectangle": (4, 4),      # x1 y1 x2 y2
    "ellipse": (4, 4),        # cx cy rx ty
    "cuboid": (16, 16),       # eight image corners, or pos+rot+scale+7 zeros
    "polygon": (6, None),     # three vertices or more
    "polyline": (4, None),    # two vertices or more
    "points": (2, None),      # one vertex or more
    # A skeleton carries NO points of its own. Its geometry lives entirely in
    # its elements, one per joint, and CVAT rejects a skeleton with any
    # coordinates on the parent (serializers.py: num_points == 0).
    "skeleton": (0, 0),
}


def validate_shapes(shapes):
    """Check a payload before it is sent. Raises ValueError naming the shape.

    This exists because CVAT answers a malformed payload with HTTP 400 and a
    body that names a field, not which of several hundred shapes was wrong.
    Every rule here is one a caller can get wrong by hand: a shape type CVAT
    does not have, a points list the wrong length for its type, an odd number
    of coordinates, a negative frame. Catching them locally turns a server
    round trip into an immediate, specific message, and keeps the check
    testable without a server.
    """
    for i, s in enumerate(shapes):
        where = "shape %d" % i
        _check_one_shape(s, where, need_label=True)
        # CVAT's rule is symmetric and it rejects both halves: a skeleton
        # needs at least one element, and nothing else may carry any.
        els = s.get("elements") or []
        if s["type"] == "skeleton":
            if not els:
                raise ValueError(
                    "%s is a skeleton with no elements. The joints ARE the "
                    "skeleton; a parent on its own has no geometry" % where)
            for j, e in enumerate(els):
                _check_one_shape(e, "%s element %d" % (where, j),
                                 need_label=True)
                if e["type"] == "skeleton":
                    raise ValueError("%s element %d is itself a skeleton; "
                                     "CVAT does not nest them" % (where, j))
                if e["frame"] != s["frame"]:
                    raise ValueError(
                        "%s element %d is on frame %d but its skeleton is on "
                        "frame %d" % (where, j, e["frame"], s["frame"]))
        elif els:
            raise ValueError("%s is a %s carrying %d element(s); only a "
                             "skeleton may have them"
                             % (where, s["type"], len(els)))
        if s["type"] == "mask":
            # The runs must cover the box exactly. This is the check that
            # catches an off-by-one in the bounds, which CVAT does NOT
            # refuse: it draws the mask, shifted, and the error only shows
            # up as annotation somebody has to redo.
            try:
                rle_decode(s["points"])
            except ValueError as e:
                raise ValueError("%s: %s" % (where, e))
    return len(shapes)


def _check_one_shape(s, where, need_label):
    """Rules shared by a standalone shape and a shape inside a track.

    THE TWO CALLERS DIFFER BY EXACTLY ONE THING. A standalone shape carries
    its own label_id. A TRACKED shape does not: the label belongs to the
    track, and CVAT's TrackedShapeSerializer has no label field at all.
    Demanding one anyway rejected every valid track the first time tracking
    ran, which is what this flag is for. Reusing a validator across a
    neighbouring schema is only safe where the schemas agree.
    """
    keys = ("type", "frame", "points")
    if need_label:
        keys += ("label_id",)
    for key in keys:
        if key not in s:
            raise ValueError("%s has no %r" % (where, key))
    stype = s["type"]
    if stype not in POINT_COUNTS and stype not in ("mask", "skeleton"):
        raise ValueError("%s has unknown type %r; CVAT has %s"
                         % (where, stype,
                            ", ".join(sorted(POINT_COUNTS)) +
                            ", mask, skeleton"))
    if not isinstance(s["frame"], int) or s["frame"] < 0:
        raise ValueError("%s has frame %r; it must be a frame index"
                         % (where, s["frame"]))
    if "score" in s:
        # CVAT's ScoredAnnotationSerializer bounds it to 0..1 and answers
        # anything else with a 400 naming the field but not the shape.
        sc = s["score"]
        if (isinstance(sc, bool) or not isinstance(sc, (int, float))
                or not 0.0 <= float(sc) <= 1.0):
            raise ValueError("%s has score %r; CVAT needs a number in 0..1"
                             % (where, sc))
    if "z_order" in s:
        # The seg adapters now rank z_order, and the export paints by it, so
        # a bad value is no longer harmless. CVAT's IntegerField rejects 2.5
        # with a 400; a numpy integer never even reaches it, because json
        # cannot serialise one. Both are caught here, with the shape named.
        z = s["z_order"]
        if isinstance(z, bool) or not isinstance(z, int):
            raise ValueError("%s has z_order %r; CVAT needs a whole number"
                             % (where, z))
    if stype in POINT_COUNTS:
        n = len(s["points"])
        low, exact = POINT_COUNTS[stype]
        if exact is not None and n != exact:
            raise ValueError("%s is a %s with %d coordinates; it needs "
                             "exactly %d" % (where, stype, n, exact))
        if exact is None and (n < low or n % 2):
            raise ValueError("%s is a %s with %d coordinates; it needs an "
                             "even count of at least %d"
                             % (where, stype, n, low))


def tracked_shape(frame, stype, points, outside=False, occluded=False,
                  rotation=0.0, z_order=0):
    """One keyframe of a track.

    Every field here is in CVAT's TrackedShapeSerializer, which is
    ShapeSerializer plus `id` and `frame` (cvat/apps/engine/serializers.py).
    There is deliberately no `keyframe` key: the CVAT interface talks about
    keyframes constantly, but the API has no such field. Sending one is
    accepted and ignored, which is the worst of both worlds.
    """
    if not 0.0 <= float(rotation) <= 360.0:
        raise ValueError("rotation %r is outside CVAT's 0..360 bound"
                         % rotation)
    return {"type": stype, "frame": int(frame),
            "points": [float(v) for v in points],
            "occluded": bool(occluded), "outside": bool(outside),
            "z_order": int(z_order), "rotation": float(rotation),
            "attributes": []}


def close_track(shapes, n_frames):
    """Append the outside marker that tells CVAT the object has gone.

    THIS IS THE DETAIL THAT MAKES OR BREAKS A TRACK EXPORT. CVAT holds a
    track's last keyframe for the whole remainder of the task, so a car that
    leaves view on frame 12 of 300 stays annotated on all 288 frames after it
    unless a shape with outside=True follows. Nothing errors and nothing warns;
    the job simply fills up with boxes around empty road.

    An object still visible on the final frame needs no marker and must not be
    given one, because frame n_frames is outside the task bounds.
    """
    if not shapes:
        return shapes
    ordered = sorted(shapes, key=lambda s: s["frame"])
    last = ordered[-1]["frame"]
    if last >= n_frames - 1:
        return ordered
    tail = dict(ordered[-1])
    tail["frame"] = last + 1
    tail["outside"] = True
    return ordered + [tail]


def track(label_id, shapes, group=0):
    """A CVAT track: one object with one identity across several frames.

    The track's own `frame` is where it begins. CVAT interpolates linearly
    between the shapes given, so supplying every frame means no interpolation
    and supplying two means a straight line between them.
    """
    if not shapes:
        raise ValueError("a track needs at least one shape")
    ordered = sorted(shapes, key=lambda s: s["frame"])
    return {"label_id": int(label_id), "frame": int(ordered[0]["frame"]),
            "group": int(group), "source": "auto", "attributes": [],
            "shapes": ordered, "elements": []}


def validate_tracks(tracks, n_frames=None):
    """Check a track payload before sending it. Raises ValueError, names which.

    Same purpose as validate_shapes, plus the four rules that belong to tracks
    and that CVAT will not warn about. A mixed-type track, two shapes on one
    frame, or a missing terminator are all accepted by the server and all
    produce a job somebody then has to fix by hand.
    """
    for i, t in enumerate(tracks):
        where = "track %d" % i
        if not t.get("shapes"):
            raise ValueError("%s has no shapes" % where)
        frames = [s["frame"] for s in t["shapes"]]
        if len(set(frames)) != len(frames):
            raise ValueError("%s has two shapes on the same frame: %s"
                             % (where, frames))
        if frames != sorted(frames):
            raise ValueError("%s has its shapes out of frame order: %s"
                             % (where, frames))
        if t.get("frame") != frames[0]:
            raise ValueError("%s says it starts on frame %r but its first "
                             "shape is on frame %d"
                             % (where, t.get("frame"), frames[0]))
        types = {s["type"] for s in t["shapes"]}
        if len(types) != 1:
            raise ValueError("%s mixes shape types %s; one CVAT track carries "
                             "exactly one type" % (where, sorted(types)))
        for j, s in enumerate(t["shapes"]):
            _check_one_shape(s, "%s shape %d" % (where, j), need_label=False)
        if n_frames is not None:
            if frames[-1] >= n_frames:
                raise ValueError("%s has a shape on frame %d but the task has "
                                 "only %d frames (0..%d)"
                                 % (where, frames[-1], n_frames, n_frames - 1))
            if frames[-1] < n_frames - 1 and not t["shapes"][-1].get("outside"):
                raise ValueError(
                    "%s ends on frame %d of %d and its last shape is not "
                    "outside, so CVAT would hold this object for the %d "
                    "frames after it. Pass the shapes through close_track()."
                    % (where, frames[-1], n_frames,
                       n_frames - 1 - frames[-1]))
    return len(tracks)


def push_tracks(host, token, job_id, tracks, n_frames=None, frames=None):
    """Additive write of tracks. A separate call from push_shapes on purpose.

    A track is not a shape and does not go in the same array; the two are
    different fields of one payload, and confusing them produces a job where
    every object is a one-frame shape with no identity.

    Validation runs on the 0-based frame indexes the tracker counts in, where
    n_frames means what it says; only then does `frames` (the job's full list
    from fetch_frames) turn them into the job's CVAT frame numbers.
    """
    if not tracks:
        return 0
    try:
        validate_tracks(tracks, n_frames)
        if frames is not None:
            tracks = to_job_frames(tracks, frames)
    except ValueError as e:
        raise SystemExit("refusing to push to job %d: %s. Nothing was sent."
                         % (job_id, e))
    patch(host, "/api/jobs/%d/annotations?action=create" % job_id, token,
          {"shapes": [], "tags": [], "tracks": tracks})
    return len(tracks)


def with_source(items, source):
    """Copies of shapes or tracks with `source` set on each item and on every
    nested element and tracked shape that carries one. The builders above
    write "auto"; the push decides what the server records."""
    def fix(obj):
        obj = dict(obj)
        if "source" in obj:
            obj["source"] = source
        for key in ("elements", "shapes"):
            if isinstance(obj.get(key), list):
                obj[key] = [fix(x) for x in obj[key]]
        return obj
    return [fix(x) for x in items]


# --------------------------------------------------------------------------
# push ledger: which shapes this tool wrote, once they say "manual"
# --------------------------------------------------------------------------
# A shape pushed as source=manual looks exactly like hand work, so --clear can
# no longer find its own shapes by source. The ledger keeps, per job, the ids
# the server gave the shapes this tool created, with a hash of how each one
# looked straight after the push. Only ids, frame numbers and hashes are kept:
# no points, no pictures, nothing that has to stay on the platform.

LEDGER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ledger")


def shape_fingerprint(s):
    """Hash of what a shape IS: frame, label, type, points, flags and its
    elements. Source, id and version are left out, so a relabel does not
    count as an edit, and moving one point does."""
    def r(pts):
        return [round(float(v), 2) for v in pts or []]
    els = sorted([e.get("label_id") or 0, r(e.get("points")), bool(e.get("occluded")),
                  bool(e.get("outside"))] for e in s.get("elements") or [])
    body = [s.get("frame"), s.get("label_id"), s.get("type"), r(s.get("points")),
            bool(s.get("occluded")), bool(s.get("outside")),
            round(float(s.get("rotation") or 0), 2), els]
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def ledger_path(host, job_id, root=None):
    safe = "".join(c if c.isalnum() else "_" for c in host.split("://")[-1])
    return os.path.join(root or LEDGER_DIR, "%s_job%d.json" % (safe, job_id))


def load_ledger(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return {int(k): v for k, v in json.load(fh).items()}
    except FileNotFoundError:
        return {}


def save_ledger(path, ledger):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({str(k): v for k, v in sorted(ledger.items())}, fh, indent=0)
    os.replace(tmp, path)


def push_shapes(host, token, job_id, shapes, frames=None, source=None,
                ledger=None, origins=None):
    """Additive write, the same call the CVAT editor makes when you hit Save.

    `frames` is the job's full frame list from fetch_frames: shapes are
    validated as the adapters made them, then their frame indexes become the
    job's CVAT frame numbers. `source`, when given, is what the server records
    instead of the builders' "auto" (annotate.py passes "manual", so a sample
    shows no "(AUTO)" tag). With `ledger` (a path), the ids of the shapes this
    push created are recorded there so a later --clear can find them.
    """
    if not shapes:
        return 0
    try:
        validate_shapes(shapes)
        if frames is not None:
            shapes = to_job_frames(shapes, frames)
    except ValueError as e:
        raise SystemExit("refusing to push to job %d: %s. Nothing was sent."
                         % (job_id, e))
    if source:
        shapes = with_source(shapes, source)
    url = "/api/jobs/%d/annotations" % job_id
    before = ({s.get("id") for s in get(host, url, token).get("shapes", [])}
              if ledger else set())
    patch(host, url + "?action=create", token,
          {"shapes": shapes, "tags": [], "tracks": []})
    if ledger:
        made = [s for s in get(host, url, token).get("shapes", [])
                if s.get("id") not in before]
        if len(made) != len(shapes):
            print("WARNING: pushed %d shape(s) but %d new one(s) appeared in job "
                  "%d, and all %d are recorded as this tool's. Someone may have "
                  "saved work at the same moment: check before using --clear."
                  % (len(shapes), len(made), job_id, len(made)), file=sys.stderr)
        book = load_ledger(ledger)
        for s in made:
            rec = {"frame": s.get("frame"), "fp": shape_fingerprint(s)}
            # How the face on this frame was made ("head crop", "refit from a
            # 2x copy"), so a later --report can still flag it; only the
            # notes of the run in hand reach a report otherwise.
            if origins and s.get("frame") in origins:
                rec["how"] = origins[s.get("frame")]
            book[int(s["id"])] = rec
        save_ledger(ledger, book)
    return len(shapes)


def auto_shapes_to_clear(shapes, frames=None):
    """Which shapes a clear would delete. Pure, because it decides a delete.

    source="auto" is ours. source="manual" was drawn by a person and
    source="file" was imported, which on the course jobs is the reference
    work everyone is told to copy; neither is ever in the list.

    `frames` narrows it to those frame indexes. A run that goes wrong on
    three frames of thirty should not have to choose between keeping the
    wrong ones and deleting the right ones with them.
    """
    keep = None if frames is None else set(frames)
    return [sh for sh in shapes
            if sh.get("source") == "auto"
            and (keep is None or sh.get("frame") in keep)]


def tool_shapes_to_clear(shapes, ledger, frames=None):
    """Which shapes a clear would delete, and which of ours it keeps. Pure.

    Ours are: every source="auto" shape (runs from before pushes went out as
    manual), plus every shape the ledger says this tool created AND that
    still looks exactly as it did after the push. A recorded shape someone
    has since moved, relabelled or re-flagged is a reviewer's work now and is
    kept. Shapes the ledger does not know are never selected, whatever their
    source, so imported references and hand drawing stay.

    Returns (delete, edited_kept). `frames` narrows both to those frames.
    """
    keep = None if frames is None else set(frames)
    delete, edited = [], []
    for sh in shapes:
        if keep is not None and sh.get("frame") not in keep:
            continue
        rec = ledger.get(sh.get("id"))
        if sh.get("source") == "auto":
            delete.append(sh)
        elif rec is not None:
            (delete if rec.get("fp") == shape_fingerprint(sh) else edited).append(sh)
    return delete, edited


def clear_auto_shapes(host, token, job_id, confirm_cb=None, frames=None,
                      ledger=None):
    """Delete this tool's shapes: source=auto ones, plus those the ledger file
    at `ledger` recorded and nobody has edited since. Imported and hand-drawn
    shapes stay. With `frames`, only those frames are touched.
    """
    book = load_ledger(ledger) if ledger else {}
    ann = get(host, "/api/jobs/%d/annotations" % job_id, token)
    all_shapes = ann.get("shapes", [])
    ours, edited = tool_shapes_to_clear(all_shapes, book, frames)
    others = len(all_shapes) - len(ours)
    print("job %d holds %d shapes: %d from this tool and unedited, %d edited "
          "since the push (kept), %d others%s"
          % (job_id, len(all_shapes), len(ours), len(edited),
             others - len(edited),
             "" if frames is None else "; only frame(s) %s"
             % sorted(set(frames))), file=sys.stderr)
    if not ours:
        return 0
    if confirm_cb and not confirm_cb(len(ours), others):
        print("left alone", file=sys.stderr)
        return 0
    patch(host, "/api/jobs/%d/annotations?action=delete" % job_id, token,
          {"shapes": ours, "tags": [], "tracks": []})
    if ledger:
        for s in ours:
            book.pop(s.get("id"), None)
        save_ledger(ledger, book)
    return len(ours)


def verify_push(host, token, job_id):
    """Read the job back from the server rather than trusting our own log."""
    ann = get(host, "/api/jobs/%d/annotations" % job_id, token)
    shapes = ann.get("shapes", [])
    by_source, by_type = {}, {}
    for s in shapes:
        by_source[s.get("source")] = by_source.get(s.get("source"), 0) + 1
        by_type[s.get("type")] = by_type.get(s.get("type"), 0) + 1
    return {"total": len(shapes), "by_source": by_source, "by_type": by_type,
            "frames": len({s["frame"] for s in shapes})}
