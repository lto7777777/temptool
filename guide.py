#!/usr/bin/env python3
"""Guided mode: the same tool, asked as questions instead of typed as flags.

    python annotate.py            no arguments starts it
    python annotate.py --guide    the same

It asks where the images are (your local CVAT, the course server, or a folder
on this computer), logs in with the same hidden password prompt the flags use,
reads the job's labels and frame names, and offers only the tasks that job can
take, saying why the others do not fit. Then it previews a few frames, asks
before anything is written, and prints the command that repeats the run
without questions.

It reads the job's labels and frame list and nothing else on its own. Every
model run is annotate.main() called with the flags built here, so the data
rule, the 2D/3D job check, the track guard and the payload validation apply
exactly as they do on the command line.
"""
import os
import sys

import annotate as an
import cvatkit as ck

LOCAL = "http://localhost:8080"
COURSE = "https://cvat.edufun.ai"

# What each task needs from a job: the class names it writes (None means any
# one label the user picks) and the CVAT label types that accept its shape.
NEEDS = {
    "seg": (an.CITYSCAPES19, ("any", "polygon")),
    "segmask": (an.CITYSCAPES19, ("any", "mask")),
    "bbox": (an.BDD_DET, ("any", "rectangle")),
    "tracking": (an.BDD_DET, ("any", "rectangle")),
    "drivable": (an.BDD_AREA, ("any", "polygon")),
    "lane": (an.BDD_LANE, ("any", "polyline")),
    "cuboid3d": (sorted(set(an.MONO3D_TO_BDD.values())), ("any", "cuboid")),
    "pose": (None, ("any", "points")),
    "face": (None, ("any", "points")),
    "hand": (None, ("any", "points")),
    "skeleton": (None, ("skeleton",)),
    # Named rather than None: this task writes into the seven region labels
    # its point table knows by name, so a job without them cannot take it and
    # the guide should say so instead of offering it.
    "faceskel": (sorted(an.FACE50), ("skeleton",)),
    "lidar3d": (list(an.LIDAR_LABELS), ("any", "cuboid")),
}


def label_type(label):
    return label.get("type") or "any"


def body_skeletons(labels):
    """Skeleton labels with one sublabel per COCO joint."""
    return [l for l in labels if label_type(l) == "skeleton"
            and len(l.get("sublabels") or []) == len(an.COCO17)]


def fit(task, spec, labels, track):
    """(True, what it will use) or (False, why not) for one task and one job."""
    if spec.get("dimension") == "3d":
        # The guided run previews with --show and --limit on images; a point
        # cloud has no picture to show, so this flow would stop half way.
        return False, "a 3D point-cloud task: run it from the command line (README)"
    want = spec.get("track")
    if want and track and want != track:
        return False, "this job's frames are %s-track and %s is a %s task" % (track, task, want)
    names, types = NEEDS[task]
    usable = [l for l in labels if label_type(l) in types]
    if task == "skeleton":
        # A body pose is 17 COCO joints. A face job's region skeletons are
        # skeleton labels too, and offering pose there only fails after the
        # model has run (job 1819, course server, 2026-11-18).
        usable = body_skeletons(usable)
        if not usable:
            return False, "the job has no %d-joint body skeleton label" % len(an.COCO17)
    if names is None:
        if not usable:
            return False, "the job has no label of type %s" % " or ".join(types)
        return True, "into a label you choose"
    have = sorted(l["name"] for l in usable if l["name"] in names)
    if not have:
        return False, "none of its %d classes is a label in this job" % len(names)
    return True, "%d of its %d classes are labels here" % (len(have), len(names))


def command_line(argv):
    """The flags as one line a terminal accepts, quoting what needs it."""
    def q(x):
        x = str(x)
        return '"%s"' % x if not x or any(c in x for c in ' \t"&|<>^') else x
    return "python annotate.py " + " ".join(q(x) for x in argv)


def choose(ask, out, title, options, default=None):
    """Numbered menu. options: [(key, text)]. Returns the chosen key."""
    out(title)
    for i, (_, text) in enumerate(options, 1):
        out("  %d. %s" % (i, text))
    hint = " [%d]" % (default + 1) if default is not None else ""
    while True:
        raw = ask("choose 1-%d%s: " % (len(options), hint)).strip()
        if not raw and default is not None:
            return options[default][0]
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1][0]
        out("  type a number from 1 to %d" % len(options))


def confirm(ask, question, default=False):
    raw = ask(question + (" [Y/n] " if default else " [y/N] ")).strip().lower()
    return default if not raw else raw in ("y", "yes")


def ask_int(ask, out, question, default=None, low=1):
    hint = " [%d]" % default if default is not None else ""
    while True:
        raw = ask("%s%s: " % (question, hint)).strip()
        if not raw and default is not None:
            return default
        if raw.isdigit() and int(raw) >= low:
            return int(raw)
        out("  type a whole number of at least %d" % low)


def ask_folder(ask, out):
    while True:
        raw = ask("Folder with the images: ").strip().strip('"')
        try:
            ck.local_frames(raw)
        except ck.BadInput as e:
            out("  %s" % e)
        else:
            return raw


def pick_label(ask, out, title, names, prefer=None):
    names = sorted(names)
    default = names.index(prefer) if prefer in names else None
    return choose(ask, out, title, [(n, n) for n in names], default=default)


def task_flags(task, labels, offline, ask, out):
    """The one extra choice a task needs, as flags."""
    def usable(types):
        return [l["name"] for l in labels if label_type(l) in types]
    if task == "lane":
        lanes = [n for n in usable(("any", "polyline")) if n in an.BDD_LANE]
        out("The model finds lane lines but cannot tell their class apart, so every "
            "line gets the one class you pick; reclassify them in CVAT.")
        return ["--lane-label", pick_label(ask, out, "\nWhich lane class?", lanes)]
    if task in ("pose", "face", "hand"):
        if offline:
            return ["--point-label", "person"]
        return ["--point-label", pick_label(ask, out, "\nWhich label holds the points?",
                                            usable(("any", "points")), prefer="person")]
    if task == "skeleton":
        if offline:
            return ["--skeleton-label", "person"]
        return ["--skeleton-label", pick_label(ask, out, "\nWhich skeleton label?",
                                               [l["name"] for l in body_skeletons(labels)],
                                               prefer="person")]
    if task == "bbox":
        # The registry's default, named in the command so that the line the
        # guide prints can be run again as it stands. Its judge comes from the
        # registry too (an.default_judges). Until 2026-11-22 this named
        # yolo11s while yolo11s was the registry's only judge, so the choice
        # marked "recommended" wrote boxes that no judge had checked.
        spec = an.load_registry()["bbox"]
        default, opt_in = spec["default_model"], spec.get("opt_in_model")
        choices = [(default, "%s, on this computer (recommended)"
                    % default.rsplit(".", 1)[0])]
        if opt_in:
            choices.append(("opt-in", "%s, a BDD-trained model; its weights are a pickle "
                                      "from an individual's account, so loading them runs "
                                      "code from that account" % opt_in))
        model = choose(ask, out, "\nWhich detector?", choices, default=0)
        if model == "opt-in" and confirm(ask, "Trust and load those weights?"):
            return ["--model", opt_in, "--trust-weights"]
        return ["--model", default]
    return []


def run_cli(cli, argv, out):
    out("\nRunning: " + command_line(argv))
    # The CLI reports on stderr; without this, piped output shows its report
    # before the line saying what is running.
    sys.stdout.flush()
    try:
        return cli(argv) or 0
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1


def run(cli, ask=input, out=print):
    """Ask, then call cli(flags). cli is annotate.main; tests pass a spy."""
    try:
        return _run(cli, ask, out)
    except (KeyboardInterrupt, EOFError):
        out("\nStopped. Nothing more was written.")
        return 1


def _run(cli, ask, out):
    reg = an.load_registry()
    out("Guided mode. Nothing is written to CVAT until you say yes at the end.")
    where = choose(ask, out, "\nWhere are the images?", [
        ("local", "your local CVAT (%s)" % LOCAL),
        ("course", "the course server (%s)" % COURSE),
        ("folder", "a folder of images on this computer (offline, nothing is sent)")],
        default=0)

    offline = where == "folder"
    todo = None
    if offline:
        folder = ask_folder(ask, out)
        nframes = len(ck.local_frames(folder))
        labels = [{"name": n, "type": "any"}
                  for n in an.CITYSCAPES19 + an.BDD_DET + an.BDD_AREA + an.BDD_LANE]
        track, job = None, None
        base = ["--images", folder]
        tag = os.path.basename(os.path.abspath(folder)) or "images"
    else:
        host = LOCAL if where == "local" else COURSE
        user = ask("CVAT username: ").strip()
        job = ask_int(ask, out, "Job id")
        token = ck.token_for(host, user or None)
        # In this process only, so the runs below reuse the login instead of
        # asking for the password again. Never written anywhere.
        os.environ["CVAT_TOKEN"] = token
        labels = ck.label_info(host, token, job)
        frames = ck.fetch_frames(host, token, job)
        track = an.frames_track(frames)
        nframes = len(frames)
        base = ["--job", str(job), "--host", host] + (["--user", user] if user else [])
        tag = "job%d" % job
        out("job %d: %d frame(s), %d label(s)%s" % (
            job, nframes, len(labels), ", %s track" % track if track else ""))
        if not nframes:
            out("This job has no frames, so there is nothing to annotate.")
            return 1
        # Course jobs arrive with reference shapes on some frames, to follow
        # as examples. A run that writes over them leaves two copies of every
        # object for someone to delete, so the default is to leave them alone.
        # annotated_frames answers in CVAT frame numbers, which on a job that
        # is not the first part of its task start well above 0.
        numbers = {ck.frame_number(f) for f in frames}
        busy = ck.annotated_frames(host, token, job) & numbers
        if busy:
            out("%d of %d frames already hold shapes: reference examples, earlier "
                "runs or hand work." % (len(busy), nframes))
            if confirm(ask, "Leave those frames alone?", True):
                if len(busy) >= nframes:
                    out("Every frame already holds shapes, so there is nothing left to "
                        "pre-annotate.")
                    return 0
                base.append("--skip-annotated")
                todo = nframes - len(busy)

    fits, misfits = [], []
    for task, spec in reg.items():
        ok, detail = (True, "offline") if offline else fit(task, spec, labels, track)
        (fits if ok else misfits).append((task, spec, detail))
    if not fits:
        out("\nNo task can write into this job's labels:")
        for task, _, detail in misfits:
            out("  %-9s %s" % (task, detail))
        out("Add the labels in CVAT, then run this again.")
        return 1
    if misfits:
        out("\nNot offered for this job:")
        for task, _, detail in misfits:
            out("  %-9s %s" % (task, detail))
    task = choose(ask, out, "\nWhat should the tool annotate?",
                  [(t, "%-9s %s (%s)" % (t, s["label"], d)) for t, s, d in fits])

    run_args = ["--task", task] + base + task_flags(task, labels, offline, ask, out)

    if todo is None:
        todo = nframes
    n = ask_int(ask, out, "\nHow many frames to preview first", default=min(3, todo))
    if where == "course":
        out("The course server's frames stay on it, so the preview opens in a window "
            "and nothing is saved.")
        look = ["--show"] if confirm(ask, "Open the preview window?", True) else []
    else:
        look = ["--preview", os.path.abspath(os.path.join("previews", "%s_%s" % (tag, task)))]
        if confirm(ask, "Also show them in a window?", False):
            look.append("--show")
    code = run_cli(cli, run_args + ["--dry-run", "--stats", "--limit", str(n)] + look, out)
    if code:
        out("\nThe preview run stopped (exit %s). Nothing was written to CVAT." % code)
        return code

    final = run_args
    if offline:
        out("\nThis was an offline run, so there is nothing to push.")
        # The repeat command needs something to do, or the CLI refuses it
        # ("nothing would happen"): the same pictures, for every frame.
        final = run_args + ["--stats"] + look
    else:
        left = (" The %d frame(s) that already hold shapes are left alone."
                % (nframes - todo)) if todo < nframes else ""
        out("\nPushing runs the model on %d frame(s) of job %d (the preview covered %d) "
            "and writes the shapes into the job.%s" % (todo, job, min(n, todo), left))
        if confirm(ask, "Push now?", False):
            final = run_args + ["--push", "--stats"]
            if confirm(ask, "First delete the shapes earlier runs of this tool added to the "
                            "job? Shapes people drew stay.", False):
                final.append("--clear")
            code = run_cli(cli, final, out)
        else:
            out("Nothing was pushed.")
            final = run_args + ["--push"]
    out("\nThe same run without questions, for next time:\n  " + command_line(final))
    return code
