#!/usr/bin/env python3
"""A page for the Day 11 demo, so it can be driven without typing flags.

    python demo_day11_ui.py                      # render only
    python demo_day11_ui.py --user <cvat user>   # also lets the page push

It serves one page on 127.0.0.1: pick an image set, move four sliders, press
Run, look at the overlay and the table, then press Push to build the task on
your own CVAT.

THE PAGE HAS NO PASSWORD FIELD, on purpose. When --user is given the login
happens once in this terminal through getpass before the server starts, and the
token stays in memory here. A browser form would put the password through the
page, the request log and the browser's autofill for no gain.

It binds to 127.0.0.1, so it is reachable from this machine only, and it
refuses to push to any CVAT that is not local, the rule demo_push.py follows.
"""
import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cvatkit as ck  # noqa: E402
import demo  # noqa: E402
import demo_day11 as d11  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = {"status": "idle", "log": [], "result": None, "pushed": None,
         "error": None, "progress": None}
LOCK = threading.Lock()
CFG = {"host": "http://localhost:8080", "token": None, "user": None,
       "out": d11.OUT}

UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(raw, fallback):
    """A name that cannot escape its folder, without refusing ordinary photos.

    The first version demanded ^[A-Za-z0-9._-]+$ and rejected everything a
    phone or a camera actually produces -- "IMG 001.jpg", "photo(1).png",
    anything with a Vietnamese name -- so "Add as a new set" failed on real
    files. Refusing is the wrong move: the only thing that matters is that the
    result cannot contain a separator or "..", and cleaning gets that without
    telling someone their file is wrongly named.
    """
    base = os.path.basename(str(raw or "")).strip()
    base = base.replace("..", ".")
    base = UNSAFE.sub("_", base).strip("._-")
    return base or fallback


def note(msg, done=None, total=None):
    """A line for the log, and where the bar should sit.

    run_adapters counts one unit per model plus one per frame. A push has no
    such count, so it passes none and the bar is left where it was with the
    label updated, rather than being faked.
    """
    with LOCK:
        STATE["log"].append(msg)
        if done is not None and total:
            STATE["progress"] = {"done": done, "total": total, "label": msg}
        elif STATE["progress"]:
            STATE["progress"] = dict(STATE["progress"], label=msg)


def folders():
    """Fixture folders that hold at least one image."""
    out = []
    for name in sorted(os.listdir(demo.FIX)):
        path = os.path.join(demo.FIX, name)
        if not os.path.isdir(path):
            continue
        n = sum(1 for f in os.listdir(path)
                if f.lower().endswith((".png", ".jpg", ".jpeg")))
        if n:
            out.append({"name": name, "images": n})
    return out


def do_run(opts):
    try:
        with LOCK:
            STATE.update(status="running", log=[], result=None, pushed=None,
                         error=None, progress={"done": 0, "total": 1,
                                               "label": "loading the models"})
        frames, paths = d11.load_frames(opts["folders"])
        if not frames:
            raise ValueError("that image set has no images in it")
        rows = d11.run_adapters(frames,
                                lane_x_tol_frac=opts["lane_x_tol"],
                                slope_tol=opts["lane_slope_tol"],
                                bonnet=opts["bonnet"],
                                det_conf=opts["det_conf"],
                                progress=note)
        made = d11.render(frames, rows, CFG["out"])
        cover = d11.coverage(frames, rows)
        todo = d11.summary(rows)
        result = {
            "frames": [{"index": f["index"], "name": f["name"],
                        "image": "/img/" + os.path.basename(p)}
                       for f, p in zip(frames, made)],
            "rows": [{"frame": i, "label": lab, "attrs": at, "note": nt}
                     for i, lab, at, _s, nt in rows],
            "coverage": [{"frame": i, "name": n, "found": k, "gaps": g}
                         for i, n, k, g in cover],
            "todo": todo,
            "shapes": len(rows),
        }
        with LOCK:
            STATE.update(status="done", result=result)
            STATE["_rows"] = rows
            STATE["_frames"] = frames
            STATE["_paths"] = paths
        note("done: %d shape(s) over %d frame(s)" % (len(rows), len(frames)))
    except Exception as e:                                  # noqa: BLE001
        # A failed run has to say why on the page, not leave a spinner turning.
        with LOCK:
            STATE.update(status="error", error="%s: %s" % (type(e).__name__, e))
        note("FAILED: %s" % e)
        traceback.print_exc()


def do_push(name):
    try:
        with LOCK:
            rows = STATE.get("_rows")
            frames = STATE.get("_frames")
            paths = STATE.get("_paths")
            STATE.update(status="pushing", pushed=None, error=None)
        if not rows:
            raise ValueError("run the models first; there is nothing to push")
        note("creating the task and uploading %d image(s)" % len(paths))
        task_id, job_id, n, tags = d11.push(CFG["host"], CFG["token"], frames,
                                            rows, paths, name)
        note("pushed %d shape(s) and %d tag(s)" % (n, tags))
        checks = d11.verify(CFG["host"], CFG["token"], job_id, rows)
        with LOCK:
            STATE.update(status="done", pushed={
                "task": task_id, "job": job_id, "shapes": n, "tags": tags,
                "url": "%s/tasks/%d/jobs/%d" % (CFG["host"].rstrip("/"),
                                                task_id, job_id),
                "checks": [{"what": w, "ok": bool(o), "detail": dt}
                           for w, o, dt in checks]})
        note("verified against the server")
    except Exception as e:                                  # noqa: BLE001
        with LOCK:
            STATE.update(status="error", error="%s: %s" % (type(e).__name__, e))
        note("PUSH FAILED: %s" % e)
        traceback.print_exc()


def save_upload(folder, files):
    """Write images the team dropped on the page into a new fixture folder."""
    if not files:
        raise ValueError("no images were sent")
    folder = safe_name(folder, "mylot")
    dest = os.path.join(demo.FIX, folder)
    os.makedirs(dest, exist_ok=True)
    written, skipped = [], []
    for n, f in enumerate(files):
        given = str(f.get("name") or "")
        try:
            raw = base64.b64decode(f.get("data", "").split(",", 1)[-1])
        except Exception:                                   # noqa: BLE001
            skipped.append("%s (could not be decoded)" % (given or "unnamed"))
            continue
        if not raw:
            skipped.append("%s (empty)" % (given or "unnamed"))
            continue
        # Any image format Pillow can open, saved out as PNG. The extension is
        # not trusted and not required: a phone may hand over HEIC named .jpg,
        # or a file with no extension at all. Pillow decoding it is the test,
        # and re-saving means the models and CVAT only ever see PNG.
        stem = os.path.splitext(safe_name(given, "img%02d" % n))[0] or \
            "img%02d" % n
        base = "%s.png" % stem
        try:
            with Image.open(io.BytesIO(raw)) as im:
                im.convert("RGB").save(os.path.join(dest, base), "PNG")
        except Exception as e:                              # noqa: BLE001
            skipped.append("%s (not an image Pillow can read: %s)"
                           % (given or "unnamed", type(e).__name__))
            continue
        written.append(base)
    if not written:
        raise ValueError("nothing was saved: " + "; ".join(skipped))
    return {"folder": folder, "written": written, "skipped": skipped}


LOCAL_NAMES = ("127.0.0.1", "localhost", "[::1]")


def from_this_page(host_header, content_type=None):
    """True when a request can only have come from the page this server serves.

    Listening on 127.0.0.1 keeps other machines out, but a page from any other
    site, open in the same browser, can still send requests to that address.
    Two things such a page cannot do: arrive with this server's own name in
    the Host header after pointing its own domain at 127.0.0.1 (DNS
    rebinding), and send a JSON content type without the CORS preflight this
    server never answers. Checking both leaves run, upload and push open to
    this page only. Pass no content type for a GET.
    """
    host = (host_header or "").strip().lower()
    if host.startswith("["):                                # [::1]:8711
        name = host.split("]")[0] + "]"
    else:
        name = host.rsplit(":", 1)[0] if ":" in host else host
    if name not in LOCAL_NAMES:
        return False
    if content_type is None:
        return True
    return content_type.split(";")[0].strip().lower() == "application/json"


def known_sets(requested, known):
    """(image sets to run, requested names that are not image sets).

    The names go straight into a path under fixtures/, so one like "../.."
    would have had the models read pictures from anywhere on the disk. Only a
    name folders() itself lists is accepted.
    """
    names = [str(x) for x in (requested or ["day11lot"])]
    return names, [n for n in names if n not in known]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):                              # quieter terminal
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not from_this_page(self.headers.get("Host")):
            self.send_error(403)
            return
        if self.path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/api/state":
            with LOCK:
                self.send_json({
                    "status": STATE["status"], "log": STATE["log"][-40:],
                    "result": STATE["result"], "pushed": STATE["pushed"],
                    "error": STATE["error"], "folders": folders(),
                    "progress": STATE["progress"],
                    "canPush": bool(CFG["token"]), "host": CFG["host"],
                    "user": CFG["user"]})
            return
        if self.path.startswith("/img/"):
            path = os.path.join(CFG["out"], os.path.basename(self.path[5:]))
            if not os.path.isfile(path):
                self.send_error(404)
                return
            with open(path, "rb") as fh:
                data = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_error(404)

    def do_POST(self):
        # Before the body is read or anything is done with it.
        if not from_this_page(self.headers.get("Host"),
                              self.headers.get("Content-Type") or ""):
            self.send_json({"error": "this server only answers its own page"}, 403)
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self.send_json({"error": "the request body was not JSON"}, 400)
            return

        if self.path == "/api/run":
            with LOCK:
                busy = STATE["status"] in ("running", "pushing")
            if busy:
                self.send_json({"error": "a run is already going"}, 409)
                return
            wanted, unknown = known_sets(payload.get("folders"),
                                         {f["name"] for f in folders()})
            if unknown:
                self.send_json({"error": "no such image set: %s"
                                         % ", ".join(unknown)}, 400)
                return
            opts = {
                "folders": wanted,
                "lane_x_tol": float(payload.get("lane_x_tol", 0.02)),
                "lane_slope_tol": float(payload.get("lane_slope_tol", 0.35)),
                "bonnet": float(payload.get("bonnet", d11.BONNET)),
                "det_conf": float(payload.get("det_conf", d11.DET_CONF)),
            }
            threading.Thread(target=do_run, args=(opts,), daemon=True).start()
            self.send_json({"started": True})
            return

        if self.path == "/api/push":
            if not CFG["token"]:
                self.send_json({"error": "this server was started without "
                                         "--user, so it cannot push"}, 403)
                return
            name = payload.get("name") or "day11 road elements (Road v1.0)"
            threading.Thread(target=do_push, args=(name,), daemon=True).start()
            self.send_json({"started": True})
            return

        if self.path == "/api/upload":
            try:
                self.send_json(save_upload(payload.get("folder"),
                                           payload.get("files") or []))
            except Exception as e:                          # noqa: BLE001
                self.send_json({"error": str(e)}, 400)
            return

        self.send_error(404)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Day 11 - road elements</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e2e2dc;
      --accent:#1d6f55;--warn:#8a4b12;--bad:#9b2d2d}
@media (prefers-color-scheme:dark){:root{--bg:#16161a;--card:#1e1e23;
      --ink:#eceae4;--mute:#a2a098;--line:#32323a;--accent:#5dcaa5;
      --warn:#e3a14a;--bad:#e08080}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,
     -apple-system,"Segoe UI",sans-serif}
header{padding:18px 24px;border-bottom:1px solid var(--line);display:flex;
       align-items:baseline;gap:14px;flex-wrap:wrap}
h1{font-size:19px;font-weight:600;margin:0}
.sub{color:var(--mute);font-size:13px}
.chip{margin-left:auto;font-size:12px;padding:3px 10px;border-radius:999px;
      border:1px solid var(--line);color:var(--mute)}
.chip.on{color:var(--accent);border-color:var(--accent)}
main{display:grid;grid-template-columns:320px 1fr;gap:20px;padding:20px 24px;
     align-items:start}
@media (max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
      padding:16px}
.card h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;
         color:var(--mute);margin:0 0 12px;font-weight:600}
label.row{display:flex;align-items:center;gap:8px;padding:5px 0;font-size:14px}
label.row .n{margin-left:auto;color:var(--mute);font-size:12px}
.slider{margin:12px 0}
.slider .top{display:flex;justify-content:space-between;font-size:13px}
.slider .top b{font-weight:600;font-variant-numeric:tabular-nums}
.slider .why{color:var(--mute);font-size:12px;margin-top:2px}
input[type=range]{width:100%;accent-color:var(--accent)}
button{font:inherit;padding:9px 14px;border-radius:8px;
       border:1px solid var(--line);background:var(--card);color:var(--ink);
       cursor:pointer}
button.go{background:var(--accent);border-color:var(--accent);color:#fff;
          width:100%;font-weight:600;margin-top:12px}
button[disabled]{opacity:.45;cursor:not-allowed}
.bar{margin-top:12px}
.bar .track{height:7px;border-radius:999px;background:var(--line);
            overflow:hidden}
.bar .fill{height:100%;width:0;background:var(--accent);border-radius:999px;
           transition:width .35s ease}
.bar .cap{display:flex;justify-content:space-between;font-size:12px;
          color:var(--mute);margin-top:5px;gap:10px}
.bar .cap span:first-child{overflow:hidden;text-overflow:ellipsis;
                           white-space:nowrap}
.bar .cap b{font-weight:600;font-variant-numeric:tabular-nums}
.log{font:12px/1.5 ui-monospace,Consolas,monospace;color:var(--mute);
     white-space:pre-wrap;margin-top:10px;max-height:150px;overflow:auto}
.strip{display:flex;gap:8px;overflow-x:auto;padding-bottom:6px}
.strip button{padding:0;border-radius:8px;overflow:hidden;flex:0 0 auto;
              border:2px solid transparent;background:none}
.strip button.sel{border-color:var(--accent)}
.strip img{display:block;height:64px}
.strip .cap{font-size:11px;color:var(--mute);padding:2px 4px}
.shot{width:100%;border-radius:8px;border:1px solid var(--line);margin-top:12px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);
      vertical-align:top}
th{color:var(--mute);font-weight:600;font-size:12px;text-transform:uppercase;
   letter-spacing:.05em}
code{font:12px ui-monospace,Consolas,monospace;background:var(--bg);
     padding:1px 5px;border-radius:4px}
.gap{color:var(--warn)}
.ok{color:var(--accent)}
.bad{color:var(--bad)}
.empty{color:var(--mute);font-style:italic}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px}
@media (max-width:1200px){.grid2{grid-template-columns:1fr}}
.hint{color:var(--mute);font-size:12px;margin-top:10px}
a{color:var(--accent)}
</style></head><body>
<header>
  <h1>Day 11 &middot; road elements</h1>
  <span class="sub">lane, drivable area, lights and signs &mdash; Guideline Road v1.0</span>
  <span class="chip" id="cvat">checking CVAT</span>
</header>
<main>
  <div>
    <div class="card">
      <h2>Images</h2>
      <div id="folders"></div>
      <div class="hint"><b>Forward dashcam frames only.</b> All three models are
        trained on BDD100K, which is a camera at windscreen height looking
        ahead. A photo from a balcony, a footbridge or a CCTV pole still
        produces shapes, and they will be wrong.</div>
      <div class="hint">Or add your own frames and annotate those.</div>
      <input type="file" id="files" multiple accept="image/*"
             style="margin-top:8px;font-size:12px;width:100%">
      <input type="text" id="setname" value="mylot" placeholder="name this set"
             style="margin-top:8px;font:inherit;font-size:13px;width:100%;
                    padding:7px 9px;border-radius:8px;background:var(--bg);
                    border:1px solid var(--line);color:var(--ink)">
      <button id="upload" style="width:100%;margin-top:8px">Add as a new set</button>
      <div id="upstat" class="hint"></div>
    </div>

    <div class="card" style="margin-top:16px">
      <h2>Settings</h2>
      <div class="slider" data-k="lane_x_tol" data-min="0" data-max="0.06"
           data-step="0.002" data-val="0.02" data-dp="3"
           data-why="How far apart two dashes may sit across the line and still be one marking"></div>
      <div class="slider" data-k="lane_slope_tol" data-min="0.05" data-max="1"
           data-step="0.05" data-val="0.35" data-dp="2"
           data-why="How much two dashes' slopes may differ"></div>
      <div class="slider" data-k="bonnet" data-min="0" data-max="0.35"
           data-step="0.01" data-val="0.12" data-dp="2"
           data-why="Bottom of the frame that is your own car, kept out of every shape"></div>
      <div class="slider" data-k="det_conf" data-min="0.05" data-max="0.6"
           data-step="0.05" data-val="0.15" data-dp="2"
           data-why="Detector threshold for lights and signs"></div>
      <button id="reset" style="width:100%;margin-top:4px;font-size:13px">Reset to defaults</button>
      <button class="go" id="run">Run the models</button>
      <button class="go" id="push" disabled
              style="background:var(--card);color:var(--ink);border-color:var(--line)">Push to my CVAT</button>
      <div class="bar" id="bar" hidden>
        <div class="track"><div class="fill" id="fill"></div></div>
        <div class="cap"><span id="barlabel"></span><b id="barpct"></b></div>
      </div>
      <div class="log" id="log"></div>
    </div>
  </div>

  <div>
    <div class="card">
      <h2>Result</h2>
      <div style="margin-bottom:12px;padding:10px 12px;border-radius:8px;
           border:1px solid var(--line);color:var(--mute);font-size:13px">
        These shapes are a first draft from three BDD100K models, which read a
        forward dashcam view and nothing else. On any other kind of photo they
        still draw something, and it will be wrong. Nothing here checks that
        for you.
      </div>
      <div id="strip" class="strip"></div>
      <img id="shot" class="shot" alt="" hidden>
      <div id="noshot" class="empty">Nothing run yet.</div>
    </div>

    <div class="grid2" style="margin-top:16px">
      <div class="card">
        <h2>What the tool filled in</h2>
        <div id="rows"></div>
      </div>
      <div class="card">
        <h2>Every frame, and what is missing</h2>
        <div id="cover"></div>
        <h2 style="margin-top:18px">No detector can see these</h2>
        <div id="todo"></div>
      </div>
    </div>

    <div class="card" id="pushcard" style="margin-top:16px" hidden>
      <h2>On CVAT</h2>
      <div id="pushed"></div>
    </div>
  </div>
</main>
<script>
var sel = 0, canPush = false, lastStatus = "", newSet = null;

function esc(s){ return String(s).replace(/[&<>]/g, function(c){
  return {"&":"&amp;","<":"&lt;",">":"&gt;"}[c]; }); }

document.querySelectorAll(".slider").forEach(function(el){
  var k = el.dataset.k, dp = +el.dataset.dp;
  el.innerHTML = '<div class="top"><span>' + k.replace(/_/g, " ") +
    '</span><b></b></div><input type="range" min="' + el.dataset.min +
    '" max="' + el.dataset.max + '" step="' + el.dataset.step +
    '" value="' + el.dataset.val + '"><div class="why">' +
    esc(el.dataset.why) + '</div>';
  var inp = el.querySelector("input"), out = el.querySelector("b");
  function show(){ out.textContent = (+inp.value).toFixed(dp); }
  inp.addEventListener("input", show); show();
});

function opts(){
  var o = {folders: []};
  document.querySelectorAll("#folders input:checked").forEach(function(c){
    o.folders.push(c.value); });
  document.querySelectorAll(".slider").forEach(function(el){
    o[el.dataset.k] = +el.querySelector("input").value; });
  return o;
}

document.getElementById("run").onclick = function(){
  var o = opts();
  if (!o.folders.length){ alert("Pick at least one image set."); return; }
  // Show the bar at once. Waiting for the first poll leaves a dead second
  // after the click, which is exactly when someone wonders if it worked.
  var bar = document.getElementById("bar");
  bar.hidden = false;
  document.getElementById("fill").style.width = "2%";
  document.getElementById("barlabel").textContent = "starting";
  document.getElementById("barpct").textContent = "";
  document.getElementById("run").disabled = true;
  fetch("/api/run", {method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(o)}).then(poll);
};

document.getElementById("push").onclick = function(){
  fetch("/api/push", {method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({})}).then(poll);
};

document.getElementById("reset").onclick = function(){
  document.querySelectorAll(".slider").forEach(function(el){
    var inp = el.querySelector("input");
    inp.value = el.dataset.val;
    inp.dispatchEvent(new Event("input"));
  });
};

document.getElementById("upload").onclick = function(){
  var inp = document.getElementById("files");
  var stat = document.getElementById("upstat");
  var btn = this;
  var folder = (document.getElementById("setname").value || "").trim();
  if (!inp.files.length){
    stat.innerHTML = '<span class="bad">Choose some images first.</span>';
    return;
  }
  if (!folder){
    stat.innerHTML = '<span class="bad">Give the set a name.</span>';
    return;
  }
  btn.disabled = true;
  stat.textContent = "reading " + inp.files.length + " file(s)...";
  var jobs = [].map.call(inp.files, function(f){
    return new Promise(function(res, rej){
      var r = new FileReader();
      r.onload = function(){ res({name: f.name, data: r.result}); };
      r.onerror = function(){ rej(new Error("could not read " + f.name)); };
      r.readAsDataURL(f);
    });
  });
  Promise.all(jobs).then(function(files){
    stat.textContent = "uploading...";
    return fetch("/api/upload", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({folder: folder, files: files})});
  }).then(function(r){ return r.json(); }).then(function(j){
    btn.disabled = false;
    if (j.error){
      stat.innerHTML = '<span class="bad">' + esc(j.error) + '</span>';
      return;
    }
    stat.innerHTML = '<span class="ok">Added ' + j.written.length +
      ' image(s) as ' + esc(j.folder) + '.</span>' +
      (j.skipped && j.skipped.length
        ? '<br><span class="gap">skipped: ' + esc(j.skipped.join("; ")) +
          '</span>' : '');
    inp.value = "";
    newSet = j.folder;
    refresh();
  }).catch(function(e){
    btn.disabled = false;
    stat.innerHTML = '<span class="bad">' + esc(e.message || e) + '</span>';
  });
};

function drawFolders(list){
  var box = document.getElementById("folders");
  if (box.dataset.filled === JSON.stringify(list)) return;
  box.dataset.filled = JSON.stringify(list);
  box.innerHTML = list.map(function(f){
    var pick = newSet || "day11lot";
    var on = f.name === pick ? " checked" : "";
    return '<label class="row"><input type="checkbox" value="' + esc(f.name) +
      '"' + on + '> ' + esc(f.name) + '<span class="n">' + f.images +
      ' image' + (f.images === 1 ? '' : 's') + '</span></label>';
  }).join("");
}

function drawResult(r){
  var strip = document.getElementById("strip");
  if (sel >= r.frames.length) sel = 0;
  strip.innerHTML = r.frames.map(function(f, i){
    return '<button data-i="' + i + '" class="' + (i === sel ? 'sel' : '') +
      '"><img src="' + f.image + '"><div class="cap">' + esc(f.name) +
      '</div></button>';
  }).join("");
  strip.querySelectorAll("button").forEach(function(b){
    b.onclick = function(){ sel = +b.dataset.i; drawResult(r); };
  });
  var shot = document.getElementById("shot");
  shot.src = r.frames[sel].image;
  shot.hidden = false;
  document.getElementById("noshot").hidden = true;

  var mine = r.rows.filter(function(x){ return x.frame === sel; });
  document.getElementById("rows").innerHTML = mine.length
    ? '<table><tr><th>label</th><th>attributes</th><th>evidence</th></tr>' +
      mine.map(function(x){
        var a = Object.keys(x.attrs).sort().map(function(k){
          return '<code>' + esc(k) + ' = ' + esc(x.attrs[k]) + '</code>';
        }).join(" ") || "&mdash;";
        return '<tr><td>' + esc(x.label) + '</td><td>' + a + '</td><td>' +
          esc(x.note) + '</td></tr>';
      }).join("") + '</table>'
    : '<div class="empty">Nothing was found on this frame.</div>';

  document.getElementById("cover").innerHTML =
    '<table><tr><th>frame</th><th>found</th><th>needs a person</th></tr>' +
    r.coverage.map(function(c){
      var found = Object.keys(c.found).sort().map(function(k){
        return k + " " + c.found[k]; }).join(", ");
      return '<tr><td>' + esc(c.name) + '</td><td>' +
        (found ? esc(found) : '<span class="bad">nothing</span>') +
        '</td><td class="gap">' + (c.gaps.length ? esc(c.gaps.join("; ")) :
        '<span class="ok">&mdash;</span>') + '</td></tr>';
    }).join("") + '</table>';

  var keys = Object.keys(r.todo).sort();
  document.getElementById("todo").innerHTML = keys.length
    ? '<table>' + keys.map(function(k){
        return '<tr><td><code>' + esc(k) + '</code></td><td>' + r.todo[k] +
          ' shape' + (r.todo[k] === 1 ? '' : 's') + '</td></tr>';
      }).join("") + '</table>'
    : '<div class="empty">Nothing.</div>';
}

function drawPushed(p){
  document.getElementById("pushcard").hidden = false;
  document.getElementById("pushed").innerHTML =
    '<p>' + p.shapes + ' shape(s) and ' + p.tags + ' tag(s) in task ' + p.task +
    ', job ' + p.job + '. <a href="' + p.url + '" target="_blank">Open in CVAT</a></p>' +
    '<table><tr><th>check</th><th>result</th><th>detail</th></tr>' +
    p.checks.map(function(c){
      return '<tr><td>' + esc(c.what) + '</td><td class="' +
        (c.ok ? 'ok">PASS' : 'bad">FAIL') + '</td><td>' + esc(c.detail) +
        '</td></tr>';
    }).join("") + '</table>';
}

function refresh(){
  return fetch("/api/state").then(function(r){ return r.json(); })
    .then(function(s){
      canPush = s.canPush;
      var chip = document.getElementById("cvat");
      chip.textContent = s.canPush
        ? "CVAT " + s.host.replace(/^https?:\/\//, "") + " as " + s.user
        : "render only - start with --user to push";
      chip.className = "chip" + (s.canPush ? " on" : "");
      drawFolders(s.folders);
      document.getElementById("log").textContent = (s.log || []).join("\n") +
        (s.error ? "\n" + s.error : "");
      var busy = s.status === "running" || s.status === "pushing";
      var bar = document.getElementById("bar");
      if (busy && s.progress){
        var p = s.progress, pct = Math.round(100 * p.done / (p.total || 1));
        bar.hidden = false;
        document.getElementById("fill").style.width = pct + "%";
        document.getElementById("barlabel").textContent = p.label;
        document.getElementById("barpct").textContent = pct + "%";
      } else if (!busy && s.result && s.progress){
        bar.hidden = false;
        document.getElementById("fill").style.width = "100%";
        document.getElementById("barlabel").textContent =
          s.status === "error" ? "stopped" : "finished";
        document.getElementById("barpct").textContent =
          s.status === "error" ? "" : "100%";
      } else if (!busy && !s.result){
        bar.hidden = true;
      }
      document.getElementById("run").disabled = busy;
      document.getElementById("run").textContent =
        s.status === "running" ? "Running..." : "Run the models";
      document.getElementById("push").disabled = busy || !canPush || !s.result;
      if (s.result) drawResult(s.result);
      if (s.pushed) drawPushed(s.pushed);
      lastStatus = s.status;
      return s;
    });
}

function poll(){
  refresh().then(function(s){
    if (s.status === "running" || s.status === "pushing")
      setTimeout(poll, 900);
  });
}
refresh();
setInterval(function(){ if (lastStatus === "idle") refresh(); }, 4000);
</script></body></html>
"""


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=CFG["host"], help="your CVAT")
    p.add_argument("--user", help="CVAT username; the password is typed here "
                                  "once, before the server starts")
    p.add_argument("--port", type=int, default=8711)
    p.add_argument("--out", default=d11.OUT, help="where overlays are written")
    a = p.parse_args()

    CFG["host"], CFG["user"], CFG["out"] = a.host, a.user, a.out
    if a.user:
        if not ck.is_local_host(a.host):
            raise SystemExit(
                "refusing to drive %s. Pushing creates a task and uploads "
                "images, and only the local CVAT is cleared for that." % a.host)
        CFG["token"] = ck.token_for(a.host, a.user)
        print("logged in to %s as %s" % (a.host, a.user))
    else:
        print("no --user, so the page can render but not push")

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print("open http://127.0.0.1:%d  (this machine only; ctrl-c to stop)"
          % a.port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
