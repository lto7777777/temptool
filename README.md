# auto-annotate

Pre-annotate a CVAT job. The task you name picks the model.

```bash
pip install -r requirements.txt                               # 11 packages, grouped by task
python annotate.py                                            # guided: asks instead of flags
python annotate.py --tasks                                    # what each task routes to
python annotate.py --task seg  --job <id> --user <MSSV> --push --ignore-bottom 0.12
python annotate.py --task pose --job <id> --user <MSSV> --push --point-label person
python annotate.py --task skeleton --job <id> --user <MSSV> --skeleton-label person_vf17 --skip-annotated --hidden occluded --push
python annotate.py --task faceskel --job <id> --user <MSSV> --skip-annotated --head-crop --push
python annotate.py --task seg  --images ./frames --stats      # offline, no CVAT
python annotate.py --task seg  --job <id> --user <MSSV> --push --dry-run
python annotate.py --job <id> --user <MSSV> --report reports/job.md   # read-only: what still needs a person
python -m unittest test_geometry                              # offline tests, no network
                                                              # (with -I: python -I -m unittest discover -s . -p test_geometry.py)
```

**`--report FILE` says which frames still need a person.** It sorts every frame of the job
into four groups:

| status | meaning |
|---|---|
| **empty** | nothing is labelled on the frame |
| **suspect** | something there breaks a guideline rule, or came from the unreliable head-crop pass |
| **incomplete** | parts were not placed: a face region missing, points marked outside, body joints not placed |
| **ok** | none of the checks fired |

Each frame in the report links straight to it in CVAT. Use `.md` for reading, `.csv` for a
spreadsheet.

On its own, with just `--job`, the report only reads the job: it loads no model and writes
nothing. That makes it work on hand-labelled jobs too, which is the cross-check. Added to a
run, it judges what the run pushed, or with `--dry-run` what the run would add, along with
the run's own notes: no face found, nobody found, extra faces left out, faces that came from
a head crop.

The checks come from the two course guidelines and live in `framecheck.py`:

- **Face:** the seven regions are all present, there's one face only (the driver's),
  mattrai is on the image's left, each brow sits above its eye, nose 10 to 13 runs down,
  the nose is above the lip, mouth corners 30/36 are at the ends, the inner lip is inside
  the outer lip, and the eye contours don't cross themselves.
- **Body:** there's one body skeleton only (the driver's), each R joint is on the image's
  right of its L twin, and no two visible joints share a spot.

"ok" means no rule fired. It does not mean the labels are right.

**faceskel detection changes (2026-11-19, measured on job 2007 only):**

- **Mouth corners.** Points 36, 42 and 46 now sit on mediapipe's mouth-corner landmarks
  (291, 78, 308). Normal-pass faces breaking a guideline rule went from 12 of 19 to 5 of 19,
  and the error against the 6 reference faces stayed level (0.0357 to 0.0360 of a face).
- **Head-crop gate.** A `--head-crop` face that breaks a shape rule is dropped, and its frame
  stays on the report as empty. The shape rules are eyes on the wrong sides, a brow below its
  eye, a nose running up the face, and an eye outline crossing itself. The mouth rules don't
  count, because good head-crop faces broke them too. On 2007's reference frames the gate kept
  all 7 head-crop faces, which were 0.02 to 0.12 of a face off. `--no-rescue-check` turns the
  gate off.

The gate has **not** been tested against job 1819's known-bad head-crop faces (37, 43, 56), so
don't take it as proof that a kept face is right. It also can't catch a mesh that has slid
sideways onto the cheek: that face still passes every rule.

A contrast-boosted retry was measured and found no new faces, so it isn't in the tool.

**More faceskel changes (2026-11-20, from a sweep of job 2010's six problem frames):**

- **Turned head crops.** If a head crop finds no face at the tilt the pose model saw, the
  tool tries it turned by ±20° and then ±40°. Every face this finds still goes through the
  gate. On job 2010, frame 94's head was tilted only 11°, which is under the old 15° trigger,
  so the crop was never turned and no face was found. Turned by 20° or 40°, the crop gave a
  face that broke no rules, and 15 of 30 sweep settings found the same face. Use
  `--crop-turns ""` to turn this off.
- **Refit.** If a face from the normal pass breaks any guideline rule, the tool tries a 2x
  copy of the frame and then the head crops. It switches to the new fit only when all three
  hold: it's the **same face** (points within 10% of the face's size), it breaks no shape
  rule, and it breaks fewer rules than the first fit. Frames 99 and 102 came out clean this
  way. Use `--no-refit` to keep the first fit.
- **Face origin in the ledger.** Each push now records how each frame's face was made, as
  "head crop" or "refit from …". `--report` reads that back, so a head-crop face from an
  earlier run keeps its suspect flag until someone edits it in CVAT. After an edit, the
  flag drops to an info line. Before this change, a second run's report showed the first
  run's head-crop faces as ok.

These numbers come from one job and six frames. Treat them as evidence, not a benchmark.

`--dry-run` runs the model, validates every shape, and prints what *would* be written.
It overrides `--push` and `--clear` rather than combining with them, so a dry run cannot
change the server. A test reads `main()` and fails if either write path is ever moved
outside that guard.

**Shapes are written `source=manual`, except lidar3d's.** The jobs are samples that students
learn from, so the canvas should not tag every object "(AUTO)". `lidar3d` is the exception:
it is the N1-01A pre-label, a model's draft that a person corrects, so its tracks go out as
`source=auto` and show the tag. `--source` overrides the default either way. A
manual shape looks the same as hand work, so the tool can't use the source to find its
own shapes. Instead, each push records the ids of the shapes it created, with a hash of
how each one looked, in `ledger/<host>_job<N>.json`. The file holds ids, frame numbers
and hashes only, and `.gitignore` keeps it out of the repo.

`--clear` deletes this tool's shapes, which means:

- every `source=auto` shape, from runs made before this change;
- every shape the ledger recorded that **still looks the way it was pushed**.

Some shapes are never deleted:

- a recorded shape that someone has since moved, relabelled or re-flagged, which now
  counts as the reviewer's work;
- any shape the ledger doesn't know, whatever its source: imported references, hand
  drawing, and shapes pushed from another machine or before the ledger existed.

If the ledger is lost, `--clear` finds nothing of the tool's manual shapes, and those have
to be removed in CVAT by hand.

Ten files, and the split matters:

| file | what it is |
|---|---|
| `annotate.py` | the CLI and the eight per-task adapters |
| `guide.py` | the guided mode: asks the questions, then runs the CLI with the flags it built |
| `cvatkit.py` | everything not specific to an annotation type: auth, frames, the data policy, shape builders, validation, push, verify |
| `framecheck.py` | the `--report` verdicts: per-frame guideline checks, pure, no server |
| `demo_day11.py` | Day 11 road elements (lanes, drivable area, lights, signs) in the course's own schema, on local images or a local CVAT task |
| `demo_day11_ui.py` | a page on 127.0.0.1 over that demo, for running it without flags |
| `roadscene.py` | the demo's checks on what the models drew: is a line a lane marking, what colour is its paint, which boxes a segmenter's light and sign pixels make. Pure, no model |
| `localcheck.py` | round-trips one adapter through a **local** CVAT so you can see what CVAT draws |
| `localcheck3d.py` | the same for a 3D point-cloud job, against a synthetic scene |
| `test_geometry.py` | offline tests: geometry, both shape layouts, the judges, the data policy |

## Guided mode: no flags to remember

Run `python annotate.py` with no arguments, or with `--guide`, and it asks instead:

1. Where the images are: your local CVAT, the course server, or a folder on this computer.
2. For a server, your username and the job id. The password prompt is the same hidden one the
   flags use, and the login is reused for the rest of the run without being saved anywhere.
3. It reads the job's labels and frame names and offers only the tasks that job can take. Every
   task it leaves out comes with the reason: a seg task on a bbox-track job, no label of the
   right type, none of the task's classes among the labels. Body pose is offered only for a
   17-joint skeleton label, not for a face job's region skeletons. If some frames already hold
   shapes, such as the course's reference examples, it says how many and asks whether to leave
   them alone. The answer defaults to yes.
4. The one extra choice a task needs: the lane class, the label that holds the points, the
   skeleton label, or which bbox detector.
5. A dry run on the first few frames, with a preview. For your local CVAT or a folder the
   pictures are saved under `previews/` in the current folder. For the course server they open
   in a window and nothing is saved, because that server's frames stay on it.
6. Whether to push. Pushing runs the model on every frame of the job, not just the preview
   frames, so the model loads a second time. It asks separately before deleting shapes an
   earlier run of this tool added.
7. The command that repeats the same run without questions.

Any account works, and all it needs is a login and a job id. The job id is the number after
`/jobs/` in the job's link; the task number is not needed. CVAT numbers frames across a whole
task, so a job that is the second part of its task starts at a later frame (job 1819 on the
course server is frames 30 to 59). The tool reads that range from the job, fetches and checks
frames by CVAT's numbers, and writes shapes to them. Until 2026-11-18 it counted every job from
frame 0. That worked only on jobs that start at 0. On any other job it could not read the
frames, could not see the reference shapes, and would have written to the wrong frames.

Each run the guide starts is the ordinary command line with the flags it built, so the data
rule, the 2D/3D job check, the track guard and the payload validation all apply unchanged.

The preview works without the guide too. `--preview DIR` writes one picture per frame with the
shapes drawn and review shapes tagged, and is refused against a remote host unless you pass
`--allow-local-copy`. `--show` puts the same pictures in a window (any key for the next frame,
Esc to stop) and writes nothing.

## A folder of images: what is read and what is skipped

`--images DIR` (and `--folder` in the Day 11 demo) takes `.jpg`, `.jpeg` and `.png` files in
name order, capital-letter extensions included. Every file is decoded once before any model
loads, so a bad file shows up at the start of a run and not partway through it.

| The folder holds | Before 2026-11-21 | Now |
|---|---|---|
| a file that is not an image, is empty, or was cut short | the whole run died in a PIL traceback | the file is skipped and named on stderr; the other frames run, numbered without a gap |
| no images, or none that can be read | `0 shape(s) pass validation`, exit 0 | one line saying so, exit 1 |
| a folder that does not exist | a `FileNotFoundError` traceback | one line saying so, exit 1 |
| a phone photo stored sideways or upside down (EXIF orientation 6, 8, 3) | read as stored: 2, 0 and 1 boxes | read upright: 14, 14 and 14 |
| a 16-bit PNG | clipped to white on conversion: 0 boxes | rescaled to its own white: 11, the same as its 8-bit copy |

The box counts are `yolo11n`, the default detector that day, on one 640 px street photo that
gives 14 boxes when stored
plainly. They show the photo is now seen the right way up. They are not a detection rate.

The check costs 0.4 to 0.6 s for the 73 fixture images (four files at a time), against 1.3 to
1.6 s one at a time. It also means a frame's width and height are the size of the pixels the
model gets, because both come from the same function.

Two limits. Reading a photo upright agrees with what CVAT records: its server swaps width and
height for EXIF orientations 5 to 8 (`image_size_within_orientation` in
`cvat/apps/engine/media_extractors.py`, develop branch, read 2026-11-21). That was read in the
source and has not been tried against a running CVAT with a rotated upload. And frames fetched
from a job do not pass through this loader. With the default `--quality compressed` the server
has already turned them upright; `--quality original` on a job of rotated photos is untested.

The Day 11 demo prints photo names to stdout. Piped or redirected, stdout is cp1252 on this
machine and cannot print a Vietnamese name, so the run did all its work and then died while
printing the result. Both command lines now escape such characters. `annotate.py` was never
affected, because it prints frame names to stderr.

## A bare command runs

`python annotate.py --task <task> --images <folder> --stats` now works for 11 of the 12 tasks
with nothing else typed. The twelfth, `lane`, stops and asks for `--lane-label`, because the
model cannot tell lane classes apart and you have to choose the one every line gets. On
2026-11-21 only 8 ran:

| Command | Before | Now |
|---|---|---|
| `--task bbox` | refused, exit 2: the default weights needed `--trust-weights` | runs. Since 2026-11-22 it is `yolo11s.pt` judged by `yolo11n.pt`: 52 boxes on the 3 fixture images, 16 of them left for review. For one day it was the other way round, 40 boxes and 4 |
| `--task face` or `--task hand` on a folder | loaded the model, then exit 1 with "this job has no label called 'face'" | runs; the task's own label stands in, like every other label on a folder run |

Against a real job a wrong `--point-label` is still an error. For face and hand it is now
reported before the model loads.

**MediaPipe's own log is filtered.** A hand run printed 38 lines on stderr and 24 of them were
MediaPipe and LiteRT talking to themselves ("Logging before InitGoogle()", "Created TensorFlow
Lite XNNPACK delegate"). A face run printed 5 such lines in 18. They come from C++, and no
environment variable removes them: `GLOG_minloglevel`, `TF_CPP_MIN_LOG_LEVEL` and
`ABSL_MIN_LOG_LEVEL` each left all 24. The tool now holds stderr back while such a model is
created, on its first call and when it is released, drops the lines of a few known shapes and
prints every other line, errors included, as it came. Both runs now show none. If the code
inside that stretch fails, nothing is dropped. `ANNOTATE_NATIVE_LOG=1` turns the filter off
and the 24 lines come back. Use it if a model ever dies without a message, because a hard
crash inside the filtered stretch takes the held-back lines with it.

**What was dropped for want of a label is counted.** COCO weights know some seventy classes a
road job has no label for, and every run used to list them all before the first frame. A run
now reports only what it threw away, in the form
`2 detection(s) of a class with no label here were dropped: bench 2`, and says nothing when
that is nothing.

## The help, by section and by task

`python annotate.py --help` lists the 71 flags in 19 titled sections, in the order a run needs
them: what to run, where the frames are, what to do with the result, the model, then the
sections that belong to particular tasks. Until 2026-11-21 it was one flat list of 69 in the
order the flags had been written, with `--push`, `--dry-run` and `--stats` at the very end and
two flags (`--host`, `--quality`) with no help at all.

`python annotate.py --task face --help` shows only what that task reads: 34 flags for face,
and between 32 (tracking) and 44 (seg and segmask) for the others. The sections follow the code, not the
help strings. A test reads which options each task's adapter uses and fails if a task's help
hides one of them. Writing that test found three help strings that named the wrong tasks:
`--min-area` is also read by drivable, `--epsilon` by lane and `--kp-conf` by faceskel.

The usage block is 5 lines where argparse used to generate 29. Argparse prints it in front of
every error, so a mistyped command now answers in 6 lines where it took 30.

Moving 69 declarations is the kind of edit that changes a default by accident. Every flag's
name, default, type and choices were recorded before the move and compared after it. All 69
defaults are identical; only help text and the names shown for values changed.

## Why one tool instead of eight

`cvatkit.py` holds the parts that were expensive to get right and should exist once.

| Fact it encodes | How it was learned |
|---|---|
| CVAT renders `application/vnd.cvat+json` | `application/json` returns 406 on every endpoint |
| Export is 403 but push is 200 for a student role | tried both; they are separate permissions |
| Frames must not be cached off a remote host | cohort rule: data stays on the platform |
| Verify by reading the job back, not by trusting our own log | a push can report success and write nothing |
| A bad payload is worth catching before it is sent | CVAT answers 400 by naming a *field*, not which of several hundred shapes was wrong |

Each annotation type is then one small adapter turning model output into CVAT shapes.

## Tasks

Run `--tasks` for the live table. Status means:

- **working** — runs, and the output has been looked at rather than merely counted
- **working-2d-cvat-verified** — additionally pushed to a real CVAT and seen rendered
- **needs-trust** — a model exists but its weights are an untrusted pickle
- **blocked** — no usable checkpoint found yet
- **unbuilt** — not attempted

## Task coverage, honestly

| task | model | how far it is verified |
|---|---|---|
| `seg` | mask2former-large-cityscapes-panoptic | pushed to job 1020 and read back from the server; riders and scooters take their class from the detector, measured on 70 photos |
| `bbox` | yolo11s (COCO), judged by yolo11n | 52 boxes over 3 images, 16 of them left for review, 15 of those right when looked at; the BDD100K-trained `dronefreak/bdd100k-yolo11m` is an opt-in that takes `--model` and `--trust-weights` |
| `pose` | yolo11x-pose (COCO 17) | offline, rendered overlay, zero on a negative control; joints the model could not see are left out |
| `face` | mediapipe face_landmarker | 478 landmarks on eyes/brows/nose/mouth/jaw, zero on a negative control |
| `hand` | mediapipe hand_landmarker | 21 landmarks on fingertips/knuckles/wrist, zero on a negative control; 4 of 5 visible hands, 2 of them flagged for review |
| `lane` | TwinLiteNet (tflite) | 8 polylines on a clean dashcam frame, overlay confirms they follow the markings |
| `drivable` | TwinLiteNet (tflite) | 16.0% of pixels, overlay confirms `direct` on the carriageway ahead |
| `cuboid3d` | mono3d_yolox_576_768.onnx | **pushed to a local CVAT and seen rendered**; 2D layout only |
| `tracking` | yolo11n.pt + ByteTrack | **pushed to a local CVAT and verified by export**; 10 identities over 20 frames, ordered-vs-shuffled control passes |
| `skeleton` | yolo11x-pose.pt | **pushed to a local CVAT and seen rendered**; 2 figures over 4 images, 71% of joints visible, 0 on a negative control |
| `segmask` | same model as `seg` | **pushed to a local CVAT and decoded back by CVAT's own code**; 86 masks over 3 images, 15 classes |
| `faceskel` | mediapipe face_landmarker | the week-2 face job's 7 region skeletons, 50 numbered points; the landmark behind each point measured against that job's own reference shapes, 6.9 px mean; 14 skeletons over 4 images, 0 on a negative control |
| `lidar3d` | CenterPoint pillar 0.2 (nuScenes), checked by PointPillars FPN (nuScenes); both rebuilt in plain PyTorch | **3D point-cloud jobs**; 73 tracks over job 2801's 40 frames with the default fine-tuned on single sweeps (78 with the keyframe-only fine-tune, 95 with the published weights, 106 before same-object duplicates were removed, 111 before the second model), 94 tracks judged by eye on the LiDAR and the six cameras (see "lidar3d" below); the 111-track version was **pushed to job 2801 and read back**: 111 tracks, 914 tracked shapes |

Nine tasks produce **shapes**; `tracking` and `lidar3d` produce **tracks**, which are a different
array of the same payload. The offline regression is
`seg 162 | drivable 3 | lane 8 | bbox 52 | face 2 | hand 4 | pose 2 | cuboid3d 4 | tracking 10 |
skeleton 2 | segmask 87 | faceskel 14 | lidar3d 73`.
A change in any of those numbers is something to investigate, not something to write down as
the new expectation. `bbox` was 40 until 2026-11-22. Its default detector changed that day, for
the reasons measured under "Boxes a second detector does not find", and the case now runs the
default where it used to pin a model. A test compares this line with the script's own numbers.

A count can hold while the thing counted falls apart, so three cases carry a second number:
`pose` and `skeleton` the joints seen (24 of 34), and `bbox` what its judge reported (36
confirmed, 16 for review). That last one catches a run whose judge did not run, which a count
of boxes cannot.

Run it with `python regress.py`. That script exists because this line used to be prose with no
command behind it: reconstructing the eight invocations took six attempts, and four of the ones
in the notes were wrong (`lane` needs `--lane-label`, `face` and `hand` need `--point-label`,
`cuboid3d` needs `--ignore-bottom 0.10`, and the bbox count was 40 with `yolo11n` but 52 with
`yolo11s`). The fixtures live in `fixtures/` for the same reason — they used to sit in a per-session
scratchpad that is deleted between sessions.

## The two week-2 course jobs, and what they broke

| job | labels | task | why not the obvious one |
|---|---|---|---|
| 1655 (task 409), 30 frames | one `person_vf17`, type skeleton, 17 sublabels named `1`..`17` | `skeleton --skeleton-label person_vf17` | `pose` writes a points shape and this job has no points label |
| 2007 (task 480), 30 frames | seven skeletons — `longmaytrai`, `longmayphai`, `songmui`, `mattrai`, `matphai`, `moingoai`, `moitrong` — 50 points numbered `0`..`49` | `faceskel` | `face` writes one 478-point cloud into a points label this job does not have |

Four things had to change, and three of them were defects rather than missing features.

**The skeleton push had never bound a sublabel id.** `adapter_skeleton` reads `a.joint_ids`
through `getattr` and falls back to placeholders `10000+i` for offline runs. Nothing in `main()`
ever set the real thing, so only `localcheck.py` — which creates its own task and does the
lookup itself — had ever pushed a skeleton. A push to a real job would have sent element labels
belonging to no job. `main()` now binds them through `cvatkit.align_sublabels` for any
`--job` run, and a dry run says how many it bound.

**Both jobs number their sublabels, so the lookup by name found nothing.** `align_sublabels`
falls back to position, sorted as numbers rather than as text: `"10"` sorts before `"2"` and that
alone would put a wrist where an eye belongs. That the order is COCO's was then measured, not
assumed — see below.

**The face job's point spec did not exist here.** `FACE50` now holds it, measured against the
job's own imported reference shapes rather than read off a diagram, with `--point-map FILE` to
replace it.

**Both jobs already hold reference work.** Each carries 10 shapes with `source="file"` on frames
1, 2, 7, 8, 13, 14, 19, 20, 25 and 26 — imported, not drawn by hand. `--skip-annotated` leaves
those frames alone, so a run writes to the other 20 and nobody has to delete a second copy of
anything.

### What was measured, on the jobs' own reference shapes

**The joint order is COCO's, and it is not left/right swapped.** yolo11x-pose against all 10
reference skeletons: mean joint error 41.4 px under the identity mapping (sublabel *k* holds
COCO joint *k-1*) against 156.5 px with the left/right pairs swapped, and the identity mapping
was closer on 10 of 10. 41.4 px is 5.9% of the figure's own bounding-box diagonal. Corroborated
twice over: the label's SVG template has the COCO topology (1 to 2 and 3, 2 to 4, 6 to 7 across
the shoulders, 12 to 13 across the hips), and the course's own `COCO_KEYPOINTS.md` numbers the
17 points in COCO order.

**`--hidden occluded` is what the guideline asks for.** It wants `v=2` for a visible joint, `v=1`
(`occluded`, position estimated) for one that is hidden but placeable, and `v=0` (`outside`) only
for a point out of frame or not estimable — and it forbids dragging an out-of-frame point to the
edge. The default stays `outside`, which is what every earlier run did; `--hidden occluded` keeps
the model's estimate and flags it. Under both, a point the model placed outside the picture is
now recorded `outside` at its original coordinates.

**Face recall is the weak part, and `--head-crop` is what fixes it.** A face is present on all 10
reference frames. mediapipe's own 0.5 floor finds 5 of them, 0.3 finds 7, 0.1 finds the same 7
and fits them slightly worse, and a 2x upscale adds nothing at any floor. The 3 it never finds
are not the smallest: a 56x55 px face is found and a 159x144 px one is not, so the misses are
head pose rather than scale.

`--head-crop` looks again inside a crop around each head a pose model locates, and turns that
crop upright first when the eye line says the face is tilted. On the same 10 reference frames it
takes recall from 7 to **10 of 10**. Measured per frame against the reference points: frame 7
comes back at 2.58 px, better than the full-frame average; frame 8, which the crop alone could
not find and only the rotation recovers, at 7.28 px; frame 2 at 32.95 px, which is a third of
that face's width and is the one an annotator would redraw. A poor fit is not unique to the crop
pass, though — frame 13 is found in the whole frame and still lands at 25.07 px. Crop-found faces
are named in the run output, because they are the ones worth opening first.

The pass is off by default: it can only ADD faces, never change one already found, and an added
face is exactly the one that deserves a look. On the offline fixtures it changes nothing — still
14 shapes, still 0 on the cats-and-dogs negative control and 0 on the raised fist, so a head box
around something that is not a person does not invent a face.

**The landmark behind each numbered face point.** For each of the 50 points, the mediapipe index
with the smallest mean distance to the reference point across those 7 faces wins: 6.9 px mean,
12.6 px worst, on faces 56-159 px wide. Three limits worth knowing. The runner-up index is
usually within 1 px, because the mesh is dense enough that several vertices sit on one feature,
so the choice is weakly determined; the nose bridge is the weakest region, where a per-frame
nearest-vertex vote picks mediapipe's canonical bridge line (168, 197, 195, 4) and the mean picks
two side vertices, separated by under 0.3 px of mean error; and the nearest vertex of all sits
about 2 px from the reference point, so roughly 5 px of the 6.9 is the cost of using one fixed
index per point rather than mediapipe missing the feature.

**What none of this measures.** Neither job has been scored against its own grader, and the
reference frames are the only ground truth here, so "6.9 px" and "41.4 px" describe agreement
with 7 and 10 reference shapes, not accuracy on the 20 frames a run actually writes.

## Tracking, and the one detail that ruins it

`--task tracking` emits CVAT **tracks**: one object, one identity, many frames. A track is
`{label_id, frame, group, source, attributes, shapes[], elements[]}` and a tracked shape is
`{id, type, frame, occluded, outside, z_order, rotation, points, attributes}`. Note what is
absent: there is **no `keyframe` field** in the API, however often the CVAT interface says the
word. Sending one is accepted and ignored.

The detail that ruins a track export is termination. CVAT holds a track's last keyframe for the
whole remainder of the task, so a car that leaves view on frame 12 of 300 stays annotated on the
288 frames after it unless a shape with `outside: true` follows. Nothing errors and nothing
warns. `cvatkit.close_track()` appends that marker, and `validate_tracks()` refuses a payload
without one, which is the only place the rule can be enforced.

Two behaviours worth knowing: frames are **sorted by index** before the tracker runs, because its
state carries from one call to the next and a shuffled sequence silently produces nonsense; and a
detection gap is **interpolated, not cut**, so an object missed on frames 5–7 but holding its id
either side keeps one track, which is what a brief occlusion deserves.

`--tracker botsort.yaml` swaps motion-only association for appearance re-identification, which
holds an identity better through an occlusion and runs slower. `--min-track-frames` (default 3)
drops identities the tracker never really confirmed. `--track-gate` (default 90 px) sets how far
an object may reappear after a gap before the track is cut rather than bridged; see
`split_reappearances`, which exists because a gate that grew with the miss count once bridged an
810 px jump between two different people.

The default detector is `yolo11n.pt`, and it stays that way after a measurement. On daytime street
frames `yolo11s` finds clearly more (see the bbox section), but on the 20-frame night sequence this
task is built around it found nothing `yolo11n` missed: 9 tracks against 10, with no track of its
own. Measure on your own footage before switching.

### What a real CVAT confirmed

Pushed to a local CVAT 2.74.1 (task 21, job 20, 20 frames) and then exported as
`CVAT for video 1.1`, because the interesting part of a track is temporal and an export can be
counted where a screenshot cannot:

| claim | how it was confirmed |
|---|---|
| tracks are stored as tracks, not shapes | server reports 10 tracks, 144 tracked shapes, **0 loose shapes** |
| CVAT interpolates between keyframes | export holds **155 boxes from 144 keyframes**; one track shows **16 boxes from 6 keyframes** |
| every stored shape is a keyframe | summed `keyframe="1"` boxes = 144, exactly the stored count |
| a terminated track stops | 6 tracks carry an `outside="1"` box as their final frame, with nothing after it |
| a track still present at the end gets no marker | the 4 tracks reaching frame 19 have none, as `close_track` intends |
| CVAT treats them as tracks, not shapes | every sidebar row reads `RECTANGLE TRACK` |
| a terminated track stops being drawn | frame 19 draws **4** boxes; the 5th row is the pedestrian whose `outside` marker sits on that frame, listed but not drawn |

**Reading the Objects panel:** its count is tracks **present**, not boxes **drawn**. A track whose
`outside` marker falls on the current frame still appears in the list, with a struck-through eye,
while nothing is drawn for it. Frame 19 showing `Items: 5` against 4 boxes is that distinction,
not a discrepancy — and the five rows matched the export track for track by label.

The export's `keyframe` attribute is **derived, not stored**: `1` for a shape that was sent, `0`
for one CVAT filled in. That is why the API model has no such field while the interface and the
XML both use the word.

Not confirmed by this: no real video has been through it. The pan sequence has constant identity
by construction, with no occlusion, no independent object motion and nothing entering or leaving.
`split_reappearances` has unit tests built from the measured 810 px case but no end-to-end
fixture fires it.

**Naming trap:** `--force-track` and the registry's `"track"` field are about the **course**
track (`week1-seg/`), not object tracking. They predate this task and were left alone rather
than renamed under a user-facing flag.

## Skeleton: why it is a separate task from `pose`

`pose` sends a person's joints as **one** `points` shape. CVAT receives a flat list of numbers
with nothing saying which pair is an elbow, so it draws a cloud of dots, no limbs, and an
annotator cannot grab a single wrist. `skeleton` sends each joint as its own sub-shape bound to
its own sublabel, and the **label** carries the edge list CVAT draws the limbs from. Different
shape type, so a different registry entry.

A skeleton **label** is not a flat label. It holds one sublabel per joint plus an SVG template,
and the template refers to joints by name: CVAT rewrites `data-label-name="nose"` into
`data-label-id="<id>"` once it has created the sublabels, so nothing has to know an id in
advance. A skeleton **shape** carries **zero** points of its own and at least one element, and
CVAT rejects both halves of that rule — a skeleton with coordinates, or any other type carrying
elements.

A joint the model could not see is marked `outside`, never dropped. The elements are positional:
drop the left ear and every joint after it silently becomes a different joint.

`--kp-conf` (default 0.5) sets that threshold. It was first measured on `yolo11n-pose`, where
the scores split cleanly: real joints 0.75 to 0.999, out-of-frame knees and ankles 0.000 to
0.022. On `yolo11x-pose`, the default now, the gap is narrower. With every joint on the fixtures
labelled by eye, joints the picture does not show (knees below the frame, the face of someone
walking away, a sliver of a person leaving the frame) scored 0.00 to 0.39, and hidden joints a
person could still place (hips under a jacket, an ear under hair) scored 0.41 to 0.98. So 0.5
errs toward precision: it catches every invented joint found, and it also marks two hidden hips
at 0.41 and 0.48 as outside. `--kp-conf 0.4` keeps those two, but it sits 0.02 above the highest
invented joint. Worth knowing: this model writes a *plausible-looking* coordinate for a joint it
cannot see rather than `(0, 0)`, so the confidence is the only thing separating them.

**`pose` leaves hidden joints out.** A `points` shape cannot say that one of its points is
hidden, so a hidden joint can only be left out or invented. Inventing was measured: on every
fixture with people, 84 of the 323 points `pose` used to write were joints the picture does not
show. The knees of a waist-up portrait landed on the jacket, nose and eyes landed on the back of
the head of people walking away, and a raised fist came out as a whole person. `pose` now
follows the same rule as `skeleton`. A joint below `--kp-conf` is left out of the list, and a
figure with fewer than `--min-joints` joints seen is dropped, which removes the fist and an 8 px
sliver at a frame edge. All 84 go, and so do the two hidden hips above. The price is that a
point's place in the list no longer names its joint, so use `skeleton` when the names matter.
`--kp-conf 0 --min-joints 0` brings every joint back.

`--min-joints` defaults to 3, and that number was checked on photos nobody tuned it on: the 140
COCO person images in the keypoint lab. At the old default of 5 it dropped 13 figures. The six
with 0 to 2 joints seen were slivers at the frame edge and a pair of arms, so dropping them is
right. All seven with 3 or 4 were real people seen in part: a man photographed from behind with
his eye, ear and shoulder in the right place (box confidence 0.94), legs showing below a curtain,
a person cut off by the frame edge, and three blurred people in the background. At 3 those seven
stay, and the fixtures do not change, because their only small figures are the fist (1 joint) and
the sliver (0).

**Use the `x` checkpoint, not `nano`.** The first version defaulted to `yolo11n-pose` for speed
and a reviewer spotted a wrist in the wrong place in CVAT. Checked against `yolo11x-pose` on the
same image: the two agree on the right wrist to within 9 px and disagree on the **left** wrist by
over 600 px. Nano put it mid-chest at confidence **0.875**; x put it low-left where the hand is
actually tucked under a folded arm, at 0.984. A high confidence score on a wrong joint is exactly
the failure `--kp-conf` cannot catch, because the model is not uncertain — it is wrong. A
joint-level task cannot afford that, whatever it saves in time.

That episode is also the cleanest example of why this tool pushes to a real CVAT and looks: the
payload was faithful the whole time. CVAT drew the joint precisely where the model put it, and
only a human looking at the picture could tell that the place was wrong.

**Crossed arms look tangled, and that is the pose.** Both people in the fixtures have their arms
folded, so the forearms cross and the skeleton looks like a knot. Every joint was checked against
the image with its name drawn beside it. Of the 24 visible joints, 23 sit where they should, and
all 24 are on the correct side of the body (the person's left on the image right). The one miss is
a wrist hidden under the other forearm: the model put it on the arm that covers it, about 110 px
from where it really is, at confidence 0.955. Its limb lengths look normal and its score is high,
so neither an anatomy check nor `--kp-conf` can catch it. When one arm hides the other, check that
wrist by eye. A rule that rejected crossing limbs would have deleted correct joints in exactly
these poses.

**Small and far people are not found, and the input size stays where it is.** `pose` and
`skeleton` hand the picture to the model at its own size, 640 on the long side. On a street
photo that leaves people out. Across 66 photos (the fixtures and 36 street scenes) the model
drew 217 figures where a detector looking at the same pictures boxed 434 people, and on the
crowd photo in `fixtures/testt` it finds 8 riders out of dozens.

Ways to find more were measured on those 66 photos, and none of them is the default:

| the model is shown | figures | what happened to the two close-up fixtures |
|---|---|---|
| 640, as now | 217 | whole figures, 13 and 11 joints seen |
| the picture at its own size | 273 | the first became two scraps of 3 and 5 joints, the second kept 6 |
| 1280 | 348 | 3 and 4 joints |
| 1600 | 393 | the first lost outright, the second kept 4 |
| 640, then 2 x 2 tiles at 640 | 295 | unchanged |

A larger input finds more small people and takes close-up people apart, and close-up people
are what the course's pose job is made of. The count of figures hides it: at 1280 the close-up
fixtures still give 2. So `regress.py` now counts the joints seen as well, 24 of 34 on those
fixtures, which two scraps of a person cannot match (forced to 1280 it reads 7).

A second pass at 1280 that may only add figures was measured too. It would add 128 on those 66
photos, most of them people 54 to 122 px tall. Looked at one by one, 115 sit on a real person
from head to foot, 3 are on a person with the joints visibly off, 2 are not people (a face on
a billboard, a jacket on a hanger) and 8 could not be called. It is not built in, for two
reasons. The course's pose guideline wants exactly one skeleton in a picture, the driver's,
and counts any other as an error. And on a person 80 px tall nobody can check a joint against
that guideline's 5 px tolerance, so "sits on a real person" is all that was verified. It would
not rescue the crowd photo either: at 1600 that photo gives 14 figures, because the riders
further back are too small for this model at any size.

**One skeleton a picture is the guideline's rule, and the tool reports it without enforcing
it.** The course's pose guideline labels only the driver and counts a second skeleton as an
error. `skeleton` writes every figure the model finds. On the 230 photos of the Day 4 keypoint
lab, 88 got more than one skeleton, and until 2026-11-22 the coverage report said nothing about
it on any of them, although it had always marked a second face. Now `--report` marks such a
frame suspect, and the run itself names the frames:

```
2 frame(s) got more than one skeleton: 3, 7. The course's pose guideline wants one a picture, the driver's. Nothing was removed, so delete the others in CVAT; --report lists these frames as suspect
```

Nothing is removed, and that is on purpose. On pictures of one person the tool drew one skeleton
127 times in 128 (the lab's 50 "easy" pictures, each looked at, and its 78 face crops), so a
second skeleton nearly always is a second person, and someone has to say which of the two
drives. That could not be measured: no cabin photo with two occupants was available to this
tool's tests. `faceskel` keeps the largest face, but the same rule for bodies would have got the
128th picture wrong. There a face fills the frame with 3 joints seen, a bystander is blurred
behind it with 5 joints over a larger area, and "the largest" is the bystander (35,256 px² round
his joints against 12,696). Going by the detector's own box the face is three times the
bystander, so a rule built on that box would have chosen right on this picture. One picture is
not a measurement, so no rule is built in. On the course's own pose job the question never came
up: 20 frames, 20 skeletons.

## Review scores: which regions to check first

`seg` and `segmask` sometimes call a pole, a railing or a smear on the road a **person**. On the
three `segtest` frames, one of them an elevated highway with no pedestrians at all, the
segmenter produced **seven** such regions, and one is a pole with perfect person geometry:
aspect 0.27, fill 0.70, a single clean piece.

None of the obvious checks catches them, and each was measured rather than assumed:

| signal | why it fails |
|---|---|
| the segmenter's own score | two of the fakes scored 0.96 and 0.97 |
| shape | fakes and small real people are indistinguishable by shape |
| a second segmenter (SegFormer) | it makes the **same** mistake on one fake (0.97) and scores small real people 0.00 |

What works is an **independent detector vouching** for the region: where a person box covers
it, it is confirmed. Across every threshold tried the detector **never vouched for a single
hallucination**, and at confidence 0.05 it confirmed 7 of 12 real people.

The other 5 real people go unconfirmed too, and nothing separates them from the fakes. So by
default an unconfirmed region is **kept and flagged**, not deleted: deleting it would delete real
people, and a person missing from a pre-annotation has to be drawn from scratch.

Every checked region is written with a CVAT `score`:

| score | meaning |
|---|---|
| **1.0** | confirmed by the detector |
| **0.4** | unconfirmed, needs a human look |

**In CVAT: Filters → `Score < 0.5`** shows exactly the regions to review. On the fixtures that
puts all seven hallucinations in front of the annotator and confirms none of them.

`--strict-classes person` drops unconfirmed regions instead, for a team that prefers precision.
The cost is stated, not hidden: on the fixtures it removes all seven fakes **and about six real
people** with them.

Vehicles get the same check. `--corroborate-classes` defaults to every class the detector can
name (person, rider, car, truck, bus, train, motorcycle, bicycle), because vehicles were measured
too: of 37 car, bus, truck and train regions on the same frames, each looked at by eye, the
detector left 3 unconfirmed, and all 3 were wrong (a street kiosk called truck, a city bus called
train, part of the kiosk's cart called car). It confirmed every real car, distant ones included.

Before this, every shape the tool pushed carried CVAT's default score of 1.0, so each one
silently claimed full confidence.

### People the segmenter left out

The opposite failure exists too. On the fixtures the detector saw two people that the segmenter
gave no region at all: a man standing mid-road that **both** segmenters label road, and someone
walking beside a bus that Mask2Former merged **into** the bus.

Where a second segmenter outlines the missed person, the tool now adds that outline, scored 0.4
so it lands in the review filter: new geometry from the secondary model should always get a
human look. That recovers the walker beside the bus.

Where **no** model outlines the person, nothing is invented. A rectangle labelled `person` would
be wrong geometry in a segmentation dataset, and it slips straight through if an annotator does
not stop to fix it. Instead the run says where to look:

```
missed persons: 1 recovered (score 0.4), 1 left to draw by hand
  frame 0: the detector sees a person at (167,228)-(189,325), conf 0.75, that no segmenter outlined
```

Adding a person needs stronger evidence than confirming one, so `--recover-conf` (0.25) sits above
`--corroborate-conf` (0.05). Recovery costs a second segmenter, measured at **+2.1 s per run
(+15%)** in separate processes; `--no-recover-misses` turns it off.

A rider counts as a person the segmenter did outline. Until 2026-11-21 only `person` regions
counted, so every rider the detector boxed was reported as missed. On 36 street photos the run
listed 58 people to draw by hand, and 49 of them were already outlined as `rider`. It now lists 9.

### Riders and scooters: two classes taken from the detector

The segmenter learned its classes on Cityscapes, which is German streets. In front of a street
full of scooters it gets two things wrong, and the detector that already vouches for its regions
is right about both. Measured on 70 photos, 36 of them busy street scenes, with every region
below judged by eye:

| | what the segmenter wrote | what was there |
|---|---|---|
| two-wheelers | 48 `bicycle` regions that only a detector motorcycle box covered | 44 scooters and motorbikes, 2 pedal cyclos, 2 carts |
| people | 160 riders: 99 as `person`, 61 as `rider` | where it wrote `rider` it was right 61 times in 62 |

So `seg` and `segmask` correct these two classes from the detector, and nothing else.

**Which two-wheeler.** A `bicycle` or `motorcycle` region is written as the other kind when a
detector box of that kind covers it and no box of its own kind does. That put 42 of the 44 right
and made 2 wrong, both pedal cyclos the detector calls motorcycle at 0.66 and 0.72. Confidence
does not separate those from the scooters, so every such change is scored 0.4 and lands in the
review filter. "No box of its own kind" is there because of one photo: a motorbike parked behind
a bicycle sits inside the bicycle's box, and a first version that let the surest covering box
decide turned that correct motorcycle into a bicycle.

**Who is riding.** A `person` region is matched to the detector person whose box overlaps it
most, and that person is asked the question `bbox` asks (see "People on two-wheelers" below).
The two boxes have to overlap by 0.3 as IoU. Under that, a woman standing behind a rider took
his box and came out a confirmed rider.

| evidence | riders, of the 99 written as person | pedestrians written as rider |
|---|---|---|
| sure: a two-wheeler at 0.50 or more | 35 | 0 |
| thin: 0.15 to 0.50, scored 0.4 | 38 | 7 |
| none, stays `person` | 26 | |

The 7 are a vendor walking her bicycle, walkers the detector drew a phantom bike under, and
someone standing among parked scooters. All 7 are flagged. Leaving the thin calls alone would
keep 38 riders mislabelled with no flag on them.

One run over the 36 street photos now writes 86 person regions as rider, 50 of them flagged, and
38 bicycle regions as motorcycle. Those are the counts the offline measurement predicted. The
run still writes 1,730 shapes; regions scored for review go from 185 to 235, which is the 50
flagged riders.

As a check outside that world the two rules were run over 250 COCO photos, which have real
bicycles in them. They changed 5 of 686 person, bicycle and motorcycle regions: 4 correctly, and
one pedestrian among parked scooters became a rider on thin evidence. No real bicycle was renamed.

What this does not cover:

- None of it was measured on the course's own frames.
- 26 of the 99 riders stay `person`. 117 more person regions near a two-wheeler were never
  judged, because no rule reaches them, so 26 is a floor.
- A pedal cyclo comes out as a motorcycle, flagged.
- The course's segmentation guideline calls anyone controlling or sitting on a vehicle a rider.
  The rule knows two-wheelers only, so someone in a tuk-tuk or a cyclo stays whatever the
  segmenter called them.
- The repair runs only between classes the detector is checking and only into labels the job
  has. The rider half also stands down for a detector that has a rider class of its own.
- It does not run with a semantic `--model`, which gives one region per class: a rule about one
  person makes no sense for a region that is every person in the frame.
- `--classes` filters on the class that is written. `--classes person` no longer returns the
  people now written as rider; ask for `person,rider`.
- A person the missed-person pass recovers is still written as `person`, on a two-wheeler or not.
  That pass recovered 3 people on the 36 photos and none of them was checked for this.

`--no-repair-classes` turns it off.

### Draw order: what the export actually paints

A CVAT polygon cannot have holes, so the road polygon around a car covers the car too. CVAT's
documentation gives the workaround: put the inner shape above the outer one on the z axis. The
export paints shapes in `z_order`, the higher one on top. This tool used to send every shape at
`z_order` 0, and ties keep creation order, so whenever the road was created after a car, the
exported mask said road where the car was.

Measured on the `segtest` frames against the segmenter's own per-pixel answer, painting the way
the export does (z order, COCO-style rasterisation; not yet confirmed through CVAT's own exporter):

| | before | after |
|---|---|---|
| car pixels exported as road | 9,728 | 945 |
| person pixels exported as road | 4,275 | 742 |
| object pixels exported under the wrong class | 7.87% | 4.07% |
| pixels claimed by two masks (`segmask`) | 2,415 | 0 |

Each shape now gets a `z_order` ranked by outline area, largest at the bottom. A shape that lies
inside another always has the smaller outline, so containment can never come out upside down.
There is a small cost: where two outlines only touch, the smaller shape now wins the shared
border. Road pixels exported as pole went from 881 to 1,002.

The 2,415 doubly claimed pixels came from the recovery above. The walker's outline was drawn on
top of the bus region that already contained the walker, so those pixels carried two labels, and
the annotation guideline forbids that. A recovered person now takes those pixels away from the
other class's region. A recovery never takes pixels that a person region already holds, and a
person the tool cannot actually draw takes nothing.

In `seg`, polygons still overlap where they nest. That is how CVAT's documentation says to make
a hole, and what counts is the exported mask. In `segmask` nothing overlaps at all.

### Outlines that export as the same pixels

CVAT's mask export turns a polygon into pixels with pycocotools, which keeps a pixel when its
centre is inside the outline (read in CVAT's own export code, datumaro 0.3). OpenCV's contours run
through the border pixels themselves, so every region lost its right and bottom edge on export.
Polygons now trace the edges between pixels, and outlines that cross themselves are repaired
first; 25 of the 162 on the fixtures did. Run through CVAT's own conversion code on the `segtest`
frames, with the polygon count unchanged:

| | before | after |
|---|---|---|
| labelled pixels exported wrong (wrong class or nothing) | 3.80% | 1.86% |
| border pixels left unpainted | 34,057 | 14,273 |

CVAT's own auto-annotation functions trace with skimage, which lands half a pixel outside these
outlines and exports worse on the same frames (2.23%). This needs `shapely`, now in
`requirements.txt`.

### Boxes a second detector does not find

`bbox` runs two detectors. One proposes the boxes and the other judges them. A box the judge
also holds (same class, IoU of at least 0.5) gets score 1.0, and one it does not hold gets 0.4.
Nothing is deleted. Since 2026-11-22 `yolo11s.pt` proposes and `yolo11n.pt` judges.

Until then it was the other way round, because this README held that the judge has to be the
stronger model. It does not. Agreement is symmetric: the same pairs of boxes agree whichever
detector proposes, so the confirmed boxes are the same either way. What the roles decide is
whose one-sided boxes get written. That was measured on 50 photos (6 BDD dashcam frames, 5
dashcam-like fixtures and 39 street photos), with every box that only one detector held looked
at:

| a box only this detector holds | boxes | right | a scrap or a second box | tuk-tuk or cyclo | wrong | unclear |
|---|---|---|---|---|---|---|
| `yolo11s` | 199 | 159 | 5 | 7 | 15 | 13 |
| `yolo11n` | 68 | 38 | 5 | 5 | 15 | 5 |

On the 11 dashcam frames alone it is 22 right of 24 against 3 right of 8. Where the two put
different classes on one object, `yolo11s` was right 11 times and `yolo11n` 3: `yolo11n` calls
SUVs truck. Six of `yolo11s`'s 15 wrong boxes are light trails in one long-exposure night photo.

| what a run writes on those 50 photos | boxes | left for review | one-sided boxes among them that are not right | real objects the other detector found that this run leaves out |
|---|---|---|---|---|
| `yolo11n` proposes, `yolo11s` judges (until 2026-11-22) | 566 | 144 | 37, and 7 unclear | 172 |
| `yolo11s` proposes, `yolo11n` judges (now) | 712 | 268 | 35, and 17 unclear | 43 |

The new order writes 129 more real objects. The wrong boxes it writes are about as many, 35
against 37, with more that could not be called. The run time is the same, 8.5 s against 8.6 s
for 36 photos, because both models run either way. The command line itself, run folder by
folder in both orders, printed exactly the counts this table was built from.

**A review score says something else now.** With `yolo11n` proposing, a flagged box was about as
often wrong as right. On the `segtest` frames 4 of 40 boxes were flagged and all 4 needed
fixing: an SUV called bus, the roof of a bus called car, a "bus" over an empty median, and a
pedestrian boxed from the head to the waist only. With `yolo11s` proposing, 16 of 52 are flagged
on those frames and 15 of them are right as drawn: ten far or parked cars, four pedestrians, and
that SUV, now called car. The wrong one is `yolo11s`'s own bus box over the median. The flag now
means that only one detector saw the box, and about three in four such boxes are fine. It is
still where to look first. In a sample of 60 boxes both detectors hold, the only ones not right
were three tuk-tuks and cyclos, which both box and the guideline has no class for, and one more
could not be called.

`--min-agreement 0.5` deletes the unconfirmed boxes. Do not use it with this pairing: on
`segtest` it would delete 15 real objects to remove one wrong box. `--ensemble ""` turns the
judge off. A model never judges itself: name `--model yolo11n.pt` and `yolo11s.pt` judges it,
and `yolo11s.pt` judges any other model too. Until 2026-11-22 the guided mode's recommended
choice named `yolo11s.pt` while that was the only judge on the list, so it wrote boxes that
nothing had checked.

What the judge cannot catch is a mistake both detectors make. Both put two people standing close
together into one box, so that box is confirmed, and both box a tuk-tuk as a car or a truck.
Both can also box the recording car's own bonnet as a car. That one is caught by where the box
sits and not by the judge: see "The recording car's own bonnet" below. A
class the judge has no name for gets no score rather than a review flag. A rider and the bike
under them overlap so much that their two boxes can count as one place: of 36 places where the
detectors seemed to disagree about a class, 13 were that, one detector holding the rider and the
other the bike.

Writing both detectors' boxes was measured and not built. The 68 boxes only `yolo11n` holds
would add 38 real objects and 25 boxes that are not right, and on the dashcam frames 3 against 5.

Checking boxes against the segmenter was the first idea, and it did worse. It caught the same
three wrong boxes but also flagged five real ones (small blurred cars, and a bus Mask2Former left
unlabelled), and it costs a segmentation model per frame.

**On BDD dashcam footage the 0.25 default misses most vehicles.** On the three BDD100K frames in
the Day 3 lab, `yolo11s` at `--conf 0.25` boxes about one visible vehicle in five, and `yolo11n`
does no better. Both models score most distant and parked cars between 0.10 and 0.25. Every box
in that band was looked at on six frames. On the three BDD frames all 7 were real cars, and
`--conf 0.10` lifts recall there to about three vehicles in five. On the three `segtest` frames,
which include an elevated highway and a night street, 17 of 24 were right. The wrong ones were
a pole and a bus shelter called bus, two median planters called car, a person called car and a
driver seen through a bus windscreen. That is the pole-called-person failure this tool works to
avoid, so the default stays at 0.25. On dashcam footage, pass `--conf 0.10` if your team checks
every box anyway. The real fix is a detector trained on BDD, such as
`dronefreak/bdd100k-yolo11m`, which this tool loads only with `--model` and `--trust-weights`.

### The recording car's own bonnet

A dashcam films over its own bonnet, or over its dashboard through the glass, and a COCO detector
calls that band along the bottom of the frame a car. On 22 BDD100K frames (6 from the Day 3 lab
and 16 from the Day 11 lab, every one looked at) the recording car shows on 16. `yolo11s` boxed
it as `car` on 4 of them, at 0.30 to 0.63, and `yolo11n` held the same box on 2 of those. So two
of the four were written as confirmed, and until 2026-11-22 nothing stopped that.

The course's box guideline has no rule for the recording car. What it does say is that a case
with no rule goes to review and that annotators don't invent one. The course's road guideline is
plainer: the car's own body is not labelled. So `bbox` keeps the box, scores it 0.4 whatever the
judge said, and names the frames at the end of the run:

```
2 box(es) on 2 frame(s) run along the bottom of the frame from side to side, as the recording car's own bonnet does: frame 3, 9. Scored 0.4 for review whatever the judge said. The course's box guideline has no rule for the recording car, so delete them or ask the mentor; --report lists these frames as suspect
```

| the four bonnet boxes on those 22 frames | before | now |
|---|---|---|
| written as confirmed | 2 | 0 |
| written for review | 2 | 4 |

The box is told by its place and not by its class. It runs at least nine tenths of the frame's
width, its bottom edge is within 3% of the frame's bottom, and its top edge is in the lower half.
That was checked on 93 pictures: those 22, the 12 fisheye frames of the Day 11 lab, 39 street
photos and 20 fixture and test pictures. Of the 995 boxes `yolo11s` writes on them the rule
picks the four on a bonnet and no other. The widest real object is a lorry that fills its picture,
0.86 of the width and nearly all of the height. Asked down to a confidence of 0.05 the two
detectors draw 5,041 boxes on the same pictures, and the rule picks 18 of them. Every one is on a
recording car, 12 different cars in all.

The box isn't deleted, because that would be this tool making up the rule the guideline leaves to
the mentor. And `--ignore-bottom` still does nothing for `bbox`, since no single line fits a job
of mixed clips. The four boxes start at 73% to 83% of the frame's height, so at the 0.12 this
README uses for `seg` none of them lies wholly below the line, and 6 of the 22 frames show no
bonnet at all.

Not measured: the course's own frames, a camera on a motorbike or in a lorry cab (its own parts
may not run the whole width), and `--task tracking`, where the same box would become a track.
There is no dashcam video on this machine to try that on. The three numbers were set after every
example had been looked at, so no picture was held back to test them. On the fisheye frames the
car's own body drew two other boxes, a "motorcycle" over the whole rear view and a "pedestrian"
on the bumper. The rule doesn't catch those. They came out for review only because one detector
alone held them.

### People on two-wheelers: rider or pedestrian

BDD100K calls a person on a bicycle or motorcycle a `rider`. A COCO detector has one word,
`person`, so on a job that has a `rider` label every rider used to come out as `pedestrian`.
The judge could not catch it, because it says `person` as well. Counted on photos where each
person was judged by eye (the fixtures, 36 street photos from the Day 8 lab, 250 COCO photos):
139 riders, 139 labelled pedestrian.

`bbox` now calls a person a rider when a two-wheeler box sits under them in riding position:
the two boxes share at least half the narrower one's width, the head is above the bike, the
person's box ends inside the bike's height, and the two are about the same size. A box cannot
tell a rider from someone standing right behind a parked bike, so the call comes in two
strengths, by the confidence of the surest two-wheeler under the person:

| Two-wheeler confidence | What is written |
|---|---|
| under 0.15 | pedestrian, as before |
| 0.15 to 0.50 | rider, scored 0.4 so it shows under Filters -> Score < 0.5 |
| 0.50 or more, and the judge sees a rider there too | rider, confirmed |

Measured with `yolo11s` proposing and `yolo11n` judging, the default since 2026-11-22:

| | riders, of 156 | pedestrians wrongly called rider |
|---|---|---|
| confirmed rider | 70 | 0 |
| rider, flagged for review | 49 | 5 |
| left as pedestrian | 37 | |

The 5 mistakes are all people standing beside or behind a parked bike, and all 5 are in the
review tier. The pedestrians that really test the rule are few: 30 people near a two-wheeler
for this proposer, among several hundred pedestrians in all. The rule was first measured the
other way round, `yolo11n` proposing and `yolo11s` judging: 52 of 139 riders confirmed, 42 more
flagged along with 5 pedestrians, 45 left. Thresholds picked then on half of the street photos
gave no confirmed mistake on the other half, and no pedestrian is confirmed as a rider under
either order. With `yolo11s` and no judge the rule confirms 86 of 156, flags 33 along with 5
pedestrians, and leaves 37.

What it does not do. 37 riders stay pedestrian because no two-wheeler was boxed under them,
mostly riders half hidden in a crowd. A two-wheeler fainter than the detection threshold counts
as evidence but is not written as a box, so a flagged rider can appear with no vehicle drawn.
The rule runs only where the job has a `rider` label and the detector has no rider class of its
own, and `tracking` does not use it. `--no-riders` switches it off.

Two details came with it. Where riders are looked for, the detector is asked for boxes down to
0.15, and the boxes at the normal threshold come out identical (checked on all 106 fixture
frames). And `--min-agreement` now counts pedestrian, person and rider as one object, so a
proposer and a judge who disagree about whether someone is riding flag that person for review
and do not delete them.

### Cuboids no detector box covers

`cuboid3d` gets the same detector check as `seg`, through the same flags. A cuboid that a
`yolo11s` box of the same class covers (containment 0.5, around its eight projected corners)
gets score 1.0. One that no such box covers gets 0.4. Measured on 27 cuboids over the 7 dashcam
frames on disk, each looked at: the 15 confirmed were all real vehicles or people. The 12 left
for review held all three clear errors, a hedge called car, a snowy kerb and a bus called car.
They also held two cuboids offset from their car, three real cars the detector missed (one boxed
at 0.046, just under the 0.05 floor) and four too small to call. Nothing is deleted unless the
class is in `--strict-classes`. The check loads the detector once per run, which costs a few
seconds, and `--corroborate-classes ""` turns it off for `seg` and `cuboid3d` alike.

### Hands MediaPipe's default misses

At its own default confidence of 0.5, MediaPipe's hand landmarker found 2 of the 5 hands visible
in the `mptest` images. It missed a hand tucked under a folded arm and both hands of the second
portrait. Lowering its detection and presence confidence was measured on the fixtures and on the
140 COCO person photos in the keypoint lab, with every hand looked at:

| setting | fixtures (5 visible) | COCO: hands emitted | COCO: right |
|---|---|---|---|
| 0.5 (MediaPipe's default) | 2 | 52 | 51 (one is a foot) |
| 0.3 | 4 | 72 | 66 |
| 0.2 | 4 | 91 | fewer: of the 36 it adds, 26 are right |

So `hand` now runs twice. The 0.5 pass is kept exactly as it was. A second pass at `--hand-conf`
(default 0.3) may only add a hand that nothing already kept overlaps (landmark-box IoU below
0.5), and every hand it adds is scored 0.4. The overlap rule matters: at 0.3 MediaPipe sometimes
finds the same hand twice, and on COCO the only overlapping pairs were two such duplicates (IoU
0.64 and 0.53). Two real neighbouring hands overlapped at 0.00. With the duplicates dropped, 16
of the 18 added hands were right. Of the other two, one had its landmarks collapsed into a line
and one was a face, and both sit in the review queue. On the fixtures, the two added hands are
the two the default missed, and both are right.

This review flag is weaker than the detector checks above. Most of what those checks flag is
wrong: all 4 flagged boxes, all 3 flagged vehicles and 7 of the 12 flagged person regions. A
hand flagged here is right about 9 times in 10, and the flag only says the model was less sure.
Use it to decide which hands to check first, not which to delete. The fifth fixture hand, half
under a folded arm, is found at no setting. `--hand-conf 0.5` turns the second pass off.

## segmask: masks instead of polygons, and what that is actually worth

`segmask` runs the same model as `seg` on the same images and produces the same boolean
regions. Only the emission differs: `seg` approximates each region with a simplified outline,
`segmask` sends the region itself.

**The encoding is easy to get subtly wrong and CVAT will not tell you.** A mask's `points` are
run lengths over the **tight crop**, row-major, followed by `[left, top, right, bottom]` with the
bounds **inclusive**. The sequence always starts with a run of zeros, so a mask whose first pixel
is set carries a leading zero-length run — drop it and the whole mask inverts. The runs must sum
to exactly the box area, and a mismatch is not rejected by the server: it draws the mask shifted,
and the error surfaces later as annotation somebody has to redo. `validate_shapes` refuses that
locally.

`cvatkit.rle_decode` exists to be the encoder's oracle, and the test vectors were **captured from
CVAT**, not from this code: the same six patterns run through `MaskConverter.dm_mask_to_cvat_rle`
inside the container match byte for byte, checkerboard and leading-zero cases included.

That was then checked end to end against a real job. 86 masks were pushed to a local CVAT, and
every stored shape was decoded twice inside the container — once by CVAT's own
`cvat_rle_to_dm_rle`, once by `cvatkit.rle_decode` — giving **identical pixel arrays on all 86**,
1,119,212 annotated pixels. A round trip that only reads the bytes back proves storage; this
asks whether CVAT's *interpretation* of them is the mask that was meant, which for an encoding
whose failure mode is a silent shift is the question that matters.

**What masks buy, measured rather than assumed.** Pixel IoU between each true region and its
rasterised polygons, on the three `seg` fixtures:

| class | polygon IoU | fill fraction |
|---|---|---|
| terrain | 0.863 | 0.04 |
| pole | 0.899 | 0.06 |
| sidewalk | 0.903 | 0.03 |
| road | 0.966 | 0.51 |
| car | 0.996 | 0.60 |
| traffic_light | **1.000** | 0.74 |
| traffic_sign | **1.000** | 0.84 |

The first version of this section claimed polygons lose small thin things like sign posts. That is
**wrong**: traffic signs are among the smallest regions here and polygons reproduce them
perfectly. The predictor is the **fill fraction**, area over bounding-box area. A region that
sprawls thinly across its box loses most; a compact one loses nothing, however small.

So this is a **trade, not an upgrade**. Masks are exact and cost the same whatever the shape;
polygons lose 3–14% of pixel agreement on sprawling classes and nothing on compact ones, and
stay editable by hand in CVAT, which a mask does not.

**How much to simplify.** `--epsilon` sets how far an outline may cut corners, as a fraction of
its length. Measured with CVAT's own export code on the three `seg` frames (162 polygons at every
setting):

| `--epsilon` | vertices | labelled pixels exported wrong |
|---|---|---|
| 0.003 | 5,933 | 2.85% |
| 0.0015 (old default) | 9,616 | 1.86% |
| 0.001 | 11,814 | 1.66% |
| **0.0007 (default)** | 13,316 | **1.30%** |
| 0.0004 | 15,243 | 1.17% |

The default is 0.0007 because that is where the curve bends. Against the old 0.0015 it exports 30%
fewer wrong pixels for 38% more vertices, and going on to 0.0004 buys less than half as much per
added vertex. Every vertex is a handle someone may have to drag, so a team that reshapes polygons
a lot can pass `--epsilon 0.0015` and accept the extra error.

`--min-area 200` was checked the same way, since a cut-off can throw away real objects. On these
frames it drops about 0.56% of labelled pixels. The 14 small-object pieces it removes (30 to 199
px) were each checked by eye: 6 were wrong, such as a "person" on a median planter and pole slivers
along car edges; 2 were real cars cut off by the frame edge; one may be a real sign; the other five
were scraps of cars already labelled or too thin to call. Lowering the cut-off would add more
shapes to delete than to keep.

## Coverage against everything CVAT can hold

CVAT has eight shape types and its annotation payload has three arrays. Seven of the eight and
two of the three are covered; `ellipse` and image-level `tags` are not. Stated as a table rather
than left to be discovered later.

| CVAT offers | this tool emits | gap |
|---|---|---|
| `rectangle` | bbox, tracking | — |
| `polygon` | seg, drivable | — |
| `polyline` | lane | — |
| `points` | face, hand, pose | — |
| `cuboid` | cuboid3d (2D layout), lidar3d (3D layout) | — |
| `ellipse` | nothing | not built |
| `mask` | segmask | — |
| `skeleton` | skeleton | — |
| `shapes[]` | every task but `tracking` and `lidar3d` | — |
| `tracks[]` | `tracking`, `lidar3d` | — |
| `tags[]` | nothing | no image-level classification |

Nothing here has been scored against ground truth, because none exists. Correctness is
still for a human to judge in CVAT.

## lidar3d: 3D cuboid tracks for a point-cloud job

The week-3 course job is nuScenes data: per frame a 32-beam LiDAR sweep and six camera
pictures, in sequences of 20 frames 0.5 s apart. Its guideline wants 3D cuboid **tracks** in
eight classes, each within a range: vehicles to 50 m, pedestrians and two-wheelers to 40 m,
barriers to 30 m.

```
python annotate.py --task lidar3d --job 2801 --user ME --dry-run --stats
python annotate.py --task lidar3d --job 2801 --user ME --push
python annotate.py --task lidar3d --images fixtures/lidar2801 --dry-run --stats
```

The frames are cut into sequences by name (`G07-M1-A-000001.pcd` belongs to `G07-M1-A`), and
within each one:

1. `lidar3d.py` runs CenterPoint (pillar 0.2, trained on nuScenes) on every sweep: by
   default the checkpoint fine-tuned on single sweeps (see "Default weights" below).
   mmdetection3d cannot be installed on this Python, so the network is rebuilt from plain
   PyTorch layers named as in the checkpoint. The weights load with `strict=True` after their
   SHA-256 is checked, and the pickle is opened with `weights_only=True`.
2. `track3d.py` works out how the recording car moved, by aligning the above-ground points of
   each sweep with the sweep before, and links the boxes in the first sweep's frame. A track's
   speed comes from its own boxes. The detector's velocity is no use from a single sweep: it
   reported 0.03 of the real speed, having been trained on ten.
3. Each track gets one size (the score-weighted median of its boxes), a yaw from the box axis
   pointed the way it moves, its gaps of up to 5 frames filled, and every cuboid standing on
   the bottom its detector box had.
4. A track is written when its best box clears its group's score and it comes within its
   range. A vehicle also needs 3 boxes, unless it starts or ends with its sequence. A track is
   cut where it leaves its range, because the guideline gives a returning object a new track,
   and closed with an outside shape.

Before the model runs, each file's point count is checked against the count CVAT lists for
that frame, so files matched to the wrong frames stop the run instead of being labelled.

Every run against a job first says what the job already holds. A push into a job that holds
any tracks, shapes or tags stops there, before a model runs or a review is paid for, because
lidar3d only adds: on job 2620 a push once put 87 tracks on top of 646 that were already
there. `--allow-nonempty-job` pushes anyway.

**Default weights since 2026-12-01: fine-tuned on single sweeps, keyframes and the sweeps
between them.** A CVAT frame carries one LiDAR sweep, while the published checkpoint learned
from ten. The default is that checkpoint fine-tuned on one sweep per frame: all 28,130 keyframes
of nuScenes' official training scenes, plus 54,860 sweeps recorded between them, labelled by
interpolating the boxes of objects annotated on both neighbouring keyframes
(`models/centerpoint_02pillar_1sweep_ftsw_nus_20261201-c3bbccf5.pth`, pinned by SHA-256 like
the published one). It was made locally with `cuboid3d_eval/training/cp_train.py`, so there is
nothing to download. Like nuScenes itself it is non-commercial, and it must never go into a
public repository (`models/` is git-ignored). Its score floors are the published ones raised by
0.10: vehicle 0.60, barrier 0.55, pedestrian 0.65 (`track3d.MIN_SCORE`). They were chosen on 75
nuScenes validation scenes and checked on 75 others, through this tool:

| measured on 75 held-out nuScenes scenes | published, its floors | keyframe fine-tune | sweep fine-tune (default) |
|---|---|---|---|
| correction cost (0.3 delete + 1 add + 0.5 edit) | 39,698 | 36,986 (-6.8%) | 36,353 (-8.4%) |
| phantom boxes / missed objects / wrong boxes | 28,056 / 16,706 / 29,150 | 18,861 / 17,291 / 28,073 | 17,469 / 17,086 / 28,052 |
| overlapping track pairs | 219 | 138 | 131 |
| detector mAP, one sweep | 0.339 | 0.448 | 0.462 |

The keyframe fine-tune was the default from 2026-11-30
(`models/centerpoint_02pillar_1sweep_ft_nus_20261130-1119aa1e.pth`). It stays pinned, with the
same floors, and the tool falls back to it by itself where the default file is missing, or to
the published file where both are missing, and says so. Against it the sweep-trained default
writes 1,392 fewer phantom boxes, mostly cars, pedestrians and barriers, and misses 205 fewer
objects, while buses need 67 more edits and 40 more kept boxes face the wrong way. On job 2801's
40 frames the default writes 73 tracks, the keyframe fine-tune 78 and the published weights 95.
To run another set, pass `--model models/<file>`; the published checkpoint then gets its own
floors (`track3d.MIN_SCORE_PUBLISHED`). Full numbers: `cuboid3d_eval/training/N1-01A_results.md`.

**Measured on job 2801 with the published weights.** 299 tracks linked, 111 written. 94 tracks
were judged by eye on a top view, a side view and the camera picture that sees them:

| group | written | judged | real | could not be called |
|---|---|---|---|---|
| vehicle | 69 | 28 | 20, 2 of them in the wrong vehicle class | 4 |
| barrier | 37 | 21 | 19 | 0 |
| pedestrian | 5 | 5 | 3 | 2 |

Two_wheels is not written at all: not one of the 10 two-wheeler tracks judged was a
two-wheeler. They were survey tripods, poles, a car's rear and a parked Jeep. Lower score
floors do not buy back what it misses either. On two whole frames it missed a standing
pedestrian at 26 m and two moving vehicles at 42-45 m, all found by the detector but scored
under the floors, and in an unbiased sample the long low-scoring vehicle and pedestrian tracks
were 5 wrong and 1 unclear.

**One object, one track.** CenterPoint removes duplicate boxes only within each of its heads,
and car, truck and bus sit in different heads, so one van can come out as a Car and a Truck in
the same sweep. Each box then started its own track, and the job got two tracks on top of each
other with different classes: 11 such pairs among job 2801's 106 tracks and 3 among job 2852's
49. Now, before linking, two boxes of one group (vehicle, barrier, pedestrian, two wheels) in
one sweep whose footprints overlap by more than 0.3 IoU count as one object, and only the
higher-scoring box is linked (`track3d.SAME_OBJECT_IOU`). That leaves 1 pair on job 2801, a
barrier split in time rather than a same-sweep duplicate, and none on job 2852. Two cars parked
side by side barely overlap from above, so they stay two tracks. Every track judged real still
has its boxes in a written track. The one that seemed to vanish had chained a parked car onto a
row of other parked cars, and those cars are written as their own tracks.

**A second model has to agree.** `pointpillars.py` runs PointPillars (FPN, also trained on
nuScenes, from the same model zoo, rebuilt and checked the same way) on every sweep, and a
vehicle or barrier track is written only if it put a box of the same group within 2 m of one
of the track's boxes: at least 0.3 for a vehicle, 0.2 for a barrier. The two models share the
training data but not the method: CenterPoint finds centres on a heat map, PointPillars fits
fixed anchors. On job 2801 that check drops 5 of the 111 tracks, and all 5 had been judged by
eye: two construction vehicles that were not there, a signboard and a sign called barriers,
and one real barrier seen on a single frame. Every judged real vehicle and pedestrian passes.
The cut-offs were read off this same job, so that is all the evidence there is, and what both
models get wrong together stays (a "car" in the trees passes both). `--no-lidar-judge` writes
without it.

**Claude can look at the camera pictures (`--lidar-review`, off by default).** For each track the
tool would write, `camreview.py` draws the box on the picture from the camera that sees it,
crops round it and asks Claude (`claude-opus-5-5`) whether a real object is there and which of
the eight classes it is. A track called not real is not written; one called another class takes
that class; unclear changes nothing. Measured on job 2801 against 92 tracks judged by eye, for
$0.78: of 48 real tracks 47 were called real and 1 unclear, and of 30 wrong ones 23 were called
not real, 3 unclear and 4 real (it accepts a real car next to a phantom box, because it is told
the drawing may be a few degrees off: a point-cloud job carries no camera calibration). On the
tracks the tool writes, it removes the "car" in the trees that both LiDAR models pass, and turns
a pickup called Car into a Truck and a sign trailer called Car into a Trailer. It costs about one
cent a track, sends one crop per track to Anthropic's API, reads the key from
`ANTHROPIC_API_KEY` or a prompt that does not echo it, and prints the tokens and dollars at the
end. The pictures come from the job and stay in memory; offline (`--images`) there are none, so
nothing is asked.

It is an **add-on**: the tool installs and runs without it, and its packages are listed apart
from the core ones. Whoever turns it on brings their own API key. No key comes with the tool;
each run asks for one at a hidden prompt, unless the user keeps their own in
`ANTHROPIC_API_KEY`. Without the add-on installed, the flag says how to install it and stops.

```
pip install -r requirements-review.txt
python annotate.py --task lidar3d --job 2801 --user ME --lidar-review --dry-run --stats
```

Rebuilding PointPillars turned up one trap worth knowing: its fourth point feature is the
point's age, not its intensity. Its training pipeline keeps x, y, z and time and drops
intensity, where CenterPoint's keeps all five. Fed intensity, it put boxes 5 m tall 8 m under
the road; fed age 0, it lands on CenterPoint's boxes within 0.02 to 0.5 m.

Tried and dropped: two sweeps per frame (this one and the one before, moved into this frame,
aged 0.5 s, the way the training input was built). The wrong tracks' scores fell, but at the
floors it lost three real vehicles, two barriers and a pedestrian, and it found none of the
misses.

Each run also prints three things it does not decide. A gap-filled cuboid is not marked
occluded, since a missed detection is not always a hidden object. A Car track 5.2 m or longer
is counted, because the guideline calls a pickup a Truck and the detector mostly calls it car.
Cuboids past their range are counted as left out.

Flags that work on images are refused with this task rather than ignored: `--preview`,
`--show`, `--clear` (it removes shapes, and this writes tracks), `--report`, and `--frames`
and `--skip-annotated`, which would cut a sequence apart. `--limit` works, and a track that
stops at the limit is still closed against the whole job, so nothing stays open on the frames
that were not run. The point clouds load into memory only; `--cache` against a remote host
needs `--allow-local-copy`, as for images. The regression case runs on `fixtures/lidar2801`,
job 2801's 40 point clouds under their own names, kept local like every fixture.

### `--lidar-bevfusion` (off by default)

One flag switches on one measured combination, and only the whole of it:

- **Detector.** The LiDAR-only branch of BEVFusion (`bevfusion3d.py`, voxel 0.075 m),
  fine-tuned for 6 passes on single nuScenes sweeps, replaces CenterPoint. `--model` is not
  read. The weights are `models/bevfusion_lidar_0075voxel_1sweep_ft_nus_20261209-e1222505.pth`.
  The loader refuses any other file by SHA-256 and opens it with `weights_only=True`.
- **Fusion.** Each sweep's BEVFusion boxes are fused with the PointPillars boxes before
  linking: same group, footprint IoU over 0.5, PointPillars weighted 0.5. A box only one
  model found keeps a reduced score.
- **Linking.** A track starts from a box scoring 0.15 and continues down to 0.12 (the default
  linking uses 0.30 and 0.15).
- **Clean-up** (`pipeline3d.py`):
  - A track's size comes from its 3 best boxes.
  - Each box keeps the corner nearest the sensor where the detector put it.
  - Floors: vehicle 0.55, barrier 0.40, pedestrian 0.45, two_wheels 0.45, so two-wheelers
    are written too.
  - A track with fewer than 5 boxes whose best score is under its floor plus 0.20 is left out.
  - The second opinion is asked only on frames that hold a BEVFusion box.
  - A track standing still within 0.5 m is written at one centre, and the range is
    applied again after that.
- **Keyframes.** Each track is written as the fewest keyframes from which CVAT's
  interpolation gives back every box within half the edit tolerance.

It refuses `--no-lidar-judge`, `--lidar-min-score` and a non-default `--lidar-min-boxes`,
since each would change one part of the combination. Tracks are still pushed as
`source=auto`, and the camera review stays a separate opt-in; it was not measured together
with this flag.

The detector needs `spconv`, which the other tasks do not, so it lives in its own virtual
environment that shares the installed packages. `annotate.py` imports `spconv` and the
BEVFusion code only when the flag is given. Without the flag, any Python runs the tool as
before. With the flag and no `spconv`, the run stops with one line that names this route.
The sparse convolutions in this `spconv` build run on CUDA only, so with the flag and no
CUDA GPU the run also stops with one line, before any frame is read.

```
python -m venv --system-site-packages .venv-spconv
.venv-spconv/Scripts/python -m pip install spconv-cu124
.venv-spconv/Scripts/python annotate.py --task lidar3d --images fixtures/lidar2801 --dry-run --stats --lidar-bevfusion
```

Measured by replaying the tool from detection caches on the 75 held-out scenes of the
nuScenes val test half, against the default lidar3d run:

| | default | `--lidar-bevfusion` |
|---|---|---|
| per-track correction actions | 32,286 | 28,928 (-10.4%) |
| frame-level cost | 36,353 | 33,830 (-6.9%) |
| matched 3D IoU | 0.625 | 0.668 |
| overlapping track pairs | 131 | 17 |
| detection time per keyframe (RTX 4060 Laptop, median) | 34 ms | about 51 ms |

The tool with the flag gives these numbers exactly when its detector is served from the
same caches. Run live on 2 calibration scenes, it gives the same 1,305 boxes, frames and
classes as the cache. Its values differ from the cache by GPU rounding that changes from
run to run (over two runs: up to about 7 mm in position and size, 0.001 in score, and up
to 0.07 rad of yaw on a few boxes), so two runs on the same frames can write slightly
different tracks. The training code that made the cache gives the tool's values exactly
when run in the same process.

Caveats:

- This is a replay, not a timed test with annotators.
- The action counts come from a model of an annotator who never wastes an action. The flag
  writes sparse keyframes, so its count is the sparse one. Counted dense on both sides, the
  gain is 8.9% (29,427).
- It writes more phantom boxes than the same detector with the default linking thresholds
  and its own floors, pedestrian 0.40 (4,326 against 3,387 on the test half), in exchange
  for fewer missed boxes.
- Choosing the keyframes takes time that grows with the cube of a track's length: about
  0.02 s for a 40-frame track, 2 s for 200 frames and 16 s for 400 frames (measured on
  this laptop). The 40-frame sequences it was measured on are fast; a job with many long
  tracks will be slow.
- The test half had already been looked at before the linking thresholds were chosen, so it
  is no longer an untouched holdout for this choice.
- The keyframe compression assumes CVAT interpolates the frames between keyframes with centre
  and size linear and rotation the short way round. Checked on a local CVAT (v2.82.0) on
  2026-12-10 with job 2801's frames: every one of the 449 boxes CVAT gave back matched that
  model within the export's rounding (7 mm, 0.005 rad).
- Long trucks and trailers are the weakest part. The flag often writes no box on them. On job
  2801 a parked truck of about 13 m with a box body gets none: the detector sees it only as
  low-scoring construction_vehicle and trailer pieces (0.33, 0.24, 0.19), all under the vehicle
  floor of 0.55, and never as a truck. On the test half, pre-labels for Truck, Trailer, Bus and
  Construction_vehicle already cost about as much to fix as drawing them from scratch (Truck
  2,648 actions against 2,625).
- Two fixes for that were tried on 2026-12-10 and left out on purpose: a separate, lower floor
  for large vehicles, and a rule that joins pieces lined up end to end into a Truck head plus a
  Trailer, as the guideline asks. On the calibration half neither lowered correction actions.
  The only setting that covers the job 2801 truck (floor 0.30, join gap 4 m) needs 142 more
  actions (+0.5%) and raises overlapping pairs from 14 to 24, although frame-level cost falls
  1.6%. Its join gap was fitted to that one truck and it was never scored on the test half. A
  rough box on a 10-15 m vehicle nearly always needs correcting anyway, so the flag leaves long
  trucks for the annotator to draw. A timed test with annotators is what could change this.

## The two cuboid layouts

CVAT has one shape type called `cuboid` carrying **two incompatible** 16-float layouts,
chosen by whether the task is 2D or 3D. Confusing them is silent: the server accepts either.

| job | layout | builder |
|---|---|---|
| 2D image | `(x0,y0 ... x7,y7)`, eight projected corners | `cvatkit.cuboid` |
| 3D point cloud | `(x,y,z, rx,ry,rz, sx,sy,sz, 0x7)` | `cvatkit.cuboid_3d` |

Corner order for the 2D layout comes from CVAT's own canvas code: the four vertical edges are
`fl=[0,1] fr=[2,3] dr=[4,5] dl=[6,7]`, index 0 of each being the top. CVAT's XML *exporter*
names those indices differently on the back face, so the two disagree; the renderer wins, and
that was settled by pushing shapes to a real job and looking, not by reading more source.

The 3D convention was settled the same way, against a synthetic cloud whose objects sit at
poses chosen in advance so the right answer was known before CVAT was asked:

- `position` is the box **centre**, not its base
- `scale` is the **full** extent per axis, not a half extent
- `rotation[2]` is yaw, **positive**, right-handed about z

**`lidar3d` writes the 3D layout, from the LiDAR itself.** Converting a monocular detection
from the camera frame into point-cloud coordinates would need a camera-to-LiDAR extrinsic that
no data here supplies, and a guessed transform would put confidently wrong boxes into a real
job. A detector that reads the point cloud needs no such transform: its boxes are already in
the sweep's own coordinates. Every 2D task is still refused against a 3D job, and `lidar3d`
is refused against a 2D job or one whose dimension could not be read, for the mirror-image
reason (its metres would be read as pixels).

**The 2D cuboids used to float above their cars.** The monocular model reports the centre of
each box, and the code read it as KITTI's bottom centre, so the bottom face was drawn at the
middle of the car: about 21 px too high at 28 m. Two independent references showed it: the
model's own 2D box, which shares no code with the projection, and yolo11s's box for the same car.
Against its own box the cuboid overlapped at IoU 0.30 to 0.42 before the fix and 0.62 to 0.90
after, with the bottom edge now within 3 px. The cuboid count never moved (still 4), which is why
nothing caught it. `regress.py` now checks where the cuboids land, not only how many there are,
and that check fails on the old reading.

## Judges: one model proposes, others vote

`--ensemble` adds judge models. The main model proposes each region; each judge answers "what
fraction of these pixels would I also call that class". This mirrors the guideline's own rule
for uncertain cases, *majority voting / inter-annotator agreement*, with models in the
annotators' seats. There are three merge rules, one per output shape: pixel vote for
segmentation, IoU matching for boxes, normalised joint displacement for poses.

```bash
python annotate.py --task seg --job 1020 --user <MSSV> --push --ignore-bottom 0.12 \
  --model facebook/mask2former-swin-large-cityscapes-panoptic \
  --ensemble nvidia/segformer-b5-finetuned-cityscapes-1024-1024
```

**Pick different architectures.** Measured on three test images:

| pair | pixel agreement |
|---|---|
| mask2former-large vs mask2former-small | 82.8% — same family, adds nothing |
| segformer-b5 vs mask2former-large | 69.5% — genuinely independent |
| segformer-b0 vs anything | 52-56% — too weak, adds noise not diversity |

**The judges rank, they do not delete.** `--min-agreement` defaults to 0. That comes from
measurement, not caution: median agreement runs `car` 0.96, `road` 0.89, `person` 0.51
(spread 0.00-1.00), `sidewalk` 0.30. `car` and `sidewalk` are both correct at those numbers.
The sidewalk really is there; the judges just disagree about where the kerb is. One cut-off
would delete real regions. What is useful is the spread inside `person`: the 0.00 ones are
invented and the 1.00 ones are real. So the run ends with a *check these first* list ordered
by agreement.

## Weights safety

A `.pt` file is a pickle, and `torch.load` executes code inside it. Fetching one from an
arbitrary account is remote code execution on whoever runs this tool, and teammates run it.
Repos outside `TRUSTED_PUBLISHERS` are refused unless `--trust-weights` is typed. This caught
the BDD100K detector, which was trained on this data and is also an individual's `best.pt` with
no safetensors alternative. That trade is yours, not the tool's.

Until 2026-11-21 that detector was also the `bbox` default, so a bare `--task bbox` was refused
and the only way forward the message offered was the risky one. A default has to run for
whoever types the command. It is now `yolo11s.pt` with `yolo11n.pt` as its judge, both from
ultralytics (the other way round for one day; the section on boxes says why it changed), and
the BDD100K weights are an explicit opt-in that `--tasks` prints:
`--model dronefreak/bdd100k-yolo11m --trust-weights`. They have never been loaded on the
machine this tool was written on, so nothing here says how much better they are.

Two things follow from that change. `--task bbox --trust-weights` without `--model` used to
load those weights and now runs the default with the flag idle, so the run says so and names
the command that still loads them. And the refusal for an untrusted `--model` now ends by
pointing at the safe route: leave the flag out.

`.onnx`, `.tflite` and `.safetensors` are not pickles and execute nothing on load, which is
why the cuboid and lane models needed no such gate.

**Model files are looked up beside the script.** Run from another folder, the tool used to pass
ultralytics a bare `yolo11x-pose.pt`. Ultralytics did not find it in that folder and would have
downloaded 118 MB from GitHub into it, although the file sits beside `annotate.py`, and the
cuboid model failed with "no such model file". Now a relative model path that is missing from
the working folder resolves to the copy beside the script. A file in the working folder still
wins, so a team's own weights of the same name are the ones used.

## Data stays on the platform

Against a non-local host, `--cache` is refused with exit code 2 **before the login prompt**,
so a refused run never contacts the server. `localhost`, `127.0.0.1` and `*.localhost` are
unrestricted, because your own CVAT is the place to iterate, and both `localcheck` scripts
refuse to run anywhere else since they create tasks. `--allow-local-copy` is the deliberate opt-out.

## drivable: input must be a dashcam view

TwinLiteNet is trained on BDD100K, filmed from behind a windscreen looking forward. On a
clean dashcam frame the drivable mask covers the carriageway at 16.0% of pixels. On elevated
CCTV of a junction it finds almost nothing (7.9% falling to 0.1%), and on a frame with
overlays already painted on the road it finds *nothing at all*, because painted pixels are
not road. Do not judge this model on the wrong camera angle.

`direct` versus `alternative` is a **heuristic, not a model output**: the network emits one
binary mask, and the lowest drivable region in the centre columns is taken as the ego lane.

That heuristic has been wrong twice, which is worth knowing before trusting it:

1. The first version sampled the bottom-centre pixel. On a dashcam that pixel is always
   dashboard, so nothing ever matched.
2. Fixing *where* it sampled did not fix *what it was allowed to pick*. It still chose the
   lowest region of any size, so a 132-pixel reflection on the bonnet beat the 44,348-pixel
   carriageway, was then dropped by `--min-area`, and the frame came back with zero
   `area/direct` while all three real regions were labelled `alternative`. The scan now
   ignores anything too small to be emitted.

**Checked against human labels.** The Day 3 lab's `easy_semantic` tier has three BDD100K
dashcam frames labelled by people for road, sidewalk, building, vegetation and sky. Painted the
way CVAT exports them, 723,138 of the 723,319 drivable pixels (99.97%) sit on labelled road, 180
on sidewalk, none on building, vegetation or sky. The output covers 84% of the labelled road,
and the rest is mostly road it should not claim: 60% of the uncovered road is the opposite lane
across a double yellow line, which BDD does not count as drivable. The remainder is the far road
beyond traffic, a shoulder, and thin
strips along lane markings that the model's own mask leaves out. `seg` on the same frames gets
95.7% of those labelled pixels right (road IoU 0.986, sky 0.959). Its largest errors are where
tree canopy meets sky or a building, which is the model's call, not the export's.

**The outlines are smoothed (2026-11-20).** The model's output is blocky, with edges in steps
of about 8 px, and tracing it pixel by pixel drew polygons that looked like staircases. Each
region's mask is now blurred slightly and cut again at one half, then simplified at 0.003 of
its outline. Measured through the adapter on 13 road photos:

| | before | after |
|---|---|---|
| polygon points | 3155 | 421 |
| stair treads (axis-aligned edges under 12 px) | 1214 | 55 |
| overlap of the new areas with the old ones | | 0.959 mean, 0.882 worst |

The blur is applied per region. Blurring the whole mask fused the ego lane with its
neighbours, which are only a lane line apart, and `regress.py` caught it (3 areas became 1).
One aerial photo lost a small blocky patch that fell under `--min-area` once rounded.
`--area-blur 0 --area-epsilon 0.0007` restores the old outlines.

## Day 11 road elements: a second opinion on what the models drew

`demo_day11.py` runs the lane model, the drivable model and a COCO detector, then writes
lanes, areas, lights and signs in the Day 11 schema. On the owner's own test photos it had
three problems, and each was measured before it was fixed (2026-11-20, 19 photos, 12 of
them distinct):

| | before | after |
|---|---|---|
| traffic lights found | 0 | 23 |
| traffic signs drawn | 0 | 13 |
| lane lines drawn | 44 | 22 |
| photos with no drivable area | 2 | 1 |

**Lights were being thrown away.** The detector found them (0.62 and 0.47 at one
intersection), but it names a COCO traffic light `traffic_light` and the demo asked for
`traffic light`, so none reached the output. `annotate.py --task bbox` had the same hole
on any job whose label is spelled with a space. Both spellings now match, in the label
lookup and in `--classes`.

**Half the lane lines were not lane lines.** Every one of the 40 lines drawn on the 12
distinct photos was judged by eye: 16 were real markings, 19 were not, 5 were unclear. The
19 were nine crosswalk edges, four kerbs, a turn arrow, the word SCHOOL, a van's shadow, a
verge and two specks. A segmenter (the `seg` task's own model, already on disk) now reads
each frame, and every line is checked against the picture:

| rule | wrong lines caught | real lines lost |
|---|---|---|
| under 7° from horizontal: it lies across the road | 9 | 0 |
| shorter than 0.012 of the diagonal | 2 | 0 |
| road on one side only and not bright enough to be paint: a kerb | 3 | 0 |
| no paint under it | 1 | 1 (a 12 px dash) |
| weak paint evidence: kept, flagged, given position `other` | 4 | 0 |

So 15 of the 19 wrong lines are dropped and the other 4 are flagged, for one tiny real dash.
Only lines that pass outright compete for `L1` and `R1`; a crosswalk edge used to take `L1`
from the real marking beside it. Colour is read as the paint's yellow shift against the
road beside it, not as an absolute colour, which is what failed on faded and night paint
in the Day 11 lab.

**Signs and more lights come from the segmenter's own pixels.** COCO knows only "stop
sign". All 46 light and sign boxes were judged by eye:

- Lights from the segmenter: 8 real, 1 wrong, 3 unclear. They are drawn and marked "check it".
- Signs from the segmenter: 7 real, 13 wrong (shop signs, haze on a windscreen, a helmet),
  3 unclear. That is too many wrong boxes, so a sign is drawn only when a second segmenter
  agrees.
  Its agreement was either under 0.02 or over 0.66, nothing in between. That keeps 4 of
  the 7 real signs and 2 of the 13 wrong ones. The rest are listed in the report as
  "possible sign, not drawn".

A frame where the lane model finds no area at all gets the segmenter's road instead, and
its note says so: that road is the whole carriageway, oncoming lanes included.

**Dashed or solid is read from the paint, not from how the lane model cut the line up.** The
demo used to call a line dashed only when the lane model returned its dashes as separate
pieces, and it rarely does. On 28 road photos (the owner's 12 and the 16 front-camera frames of
the Day 11 lab) the demo kept 59 lines. Each was judged by eye on a strip of the picture pulled
straight under the line: 26 solid, 15 dashed, 11 not lane lines and 7 unclear.

| | before | now |
|---|---|---|
| of the 26 solid lines, written `solid` | 25 | 26 |
| of the 15 dashed lines, written `dashed` | 0 | 12 |

The rule looks at the stretch between a line's first and last painted sample. On a dashed line
that stretch is paint for 0.29 to 0.66 of the way, on a solid one for 0.77 to 1.00, and the cut
is 0.72. A cut chosen on either half of the photos got every line of the other half right. For
the 17 lines that the hand-made lab sample also labels, its style and the one judged here are
the same.

The 3 dashed lines still written `solid` are a single dash each. One unbroken stretch of paint
is also what a short solid line looks like, and nothing in the paint tells the two apart. So a
`solid` read off a stretch shorter than 0.11 of the diagonal says so in its note, and the
frame's "needs a person" column counts it. That flag fell on 8 of the 41 lines: the 3 single
dashes and 5 short solid lines. All 21 `solid` reads it left alone were solid lines. It also
fell on 7 of the 18 lines that are not lane lines or could not be called.

**The page (`demo_day11_ui.py`) answers only itself.** It listens on 127.0.0.1, which keeps
other machines out. A page from another site, open in the same browser, could still send it
requests, so it now refuses any request whose Host header is not this machine and any POST
that is not JSON. That stops such a page from starting a run, dropping files into
`fixtures/` or triggering a push. The run request also accepts only the image sets the page
itself lists. Before, a folder name like `../..` would have had the models read pictures
from anywhere on the disk.

`--no-scene` switches all of this off. What it still cannot do:

- Markings the lane model never draws stay missing. On one photo that was a double yellow
  centre line, the clearest marking in the picture.
- `style` is read from the paint only when the scene check ran. With `--no-scene`, or with no
  segmenter, it goes back to counting the lane model's pieces, which got none of the 15 dashed
  lines right, and the note says which way it was read. A single dash can't be told from a
  short solid line. A solid line under broken shade or glare can read as dashed. And the cut
  depends on the brightness step: it was measured at 20, and the two kinds overlap at 15 and
  at 30. All of it comes from 41 lines on 28 daytime and dusk photos.
- Two of the confirmed signs are a McDonald's sign and a shop sign. Both segmenters take
  them for traffic signs.
- Signs that touch come back as one box.
- The bonnet cut is a fixed share of the frame (12% by default). On a photo with no bonnet
  it removes real road, so set it to 0 there.
- The thresholds come from 12 photos. Two margins are thin (7° against 8.0° for the
  shallowest real line, and paint share 0.38 against 0.42), which is why weak lines are
  flagged and not deleted.

## Track guard: bbox job vs seg job

The BBox guideline covers three shape types, not one:

| group | shape | classes |
|---|---|---|
| Object instance | rectangle | pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign |
| Drivable area | **polygon** | area/direct, area/alternative |
| Lane marking | **polyline** | lane/crosswalk, lane/double white, ... |

So `--task drivable` on a `week1-bbox` job is correct: drivable area is a polygon inside the
bbox track. The segmentation track is separate and owns the Cityscapes 19.

Nothing in CVAT enforces that, because the task carries all 32 labels from both guidelines
merged. Pushing the wrong track's classes is precisely how job 318 collected 101
out-of-taxonomy shapes. So the tool reads the frame paths, which say `week1-bbox/` or
`week1-seg/`, and refuses a mismatch with exit code 2. `--force-track` overrides it and prints a
warning. Until 2026-11-16 the flag was accepted and then never read, so the refusal was final
whatever you passed.

## Known gaps that no model closes

- **Face is 478 points, the handbook asks for 98.** Reducing 478 to a specific 98-point
  layout needs the programme's own point definition. Until that exists the output is dense
  geometry a human has to thin.
- **Small faces are not found.** On the keypoint lab's 90 face crops `face` finds all 90. On its
  140 COCO person photos it finds 17 faces, every one real and 31 to 90 px wide; the many smaller
  faces are found at no setting. Lowering MediaPipe's confidence to 0.3 added a mesh on a horse
  and some duplicate meshes, not the small faces, so the default stays. Give `face` close-ups,
  or crop the faces first.
- **Lane categories cannot be predicted.** Detectors return lane *lines*. Nothing tells you
  `single white` from `double yellow` from `road curb`, so `--lane-label` is required and
  every polyline gets that one class for a human to correct. Geometry automates, class does
  not.
- **3D needs an extrinsic, not a model.** An earlier version of this file said 3D needed
  voxelisation and box decoding written by hand. That was true of the Autoware LiDAR ONNX and
  false in general: monocular 3D detectors decode inside the graph. What is actually missing
  is the camera-to-LiDAR transform.
- **`--hfov` is a guess.** The monocular model requires camera intrinsics and CVAT frames
  carry none. Sweeping 60-110 degrees moves metric depth by 2.5x but the projected corners by
  at most 8 px, which is why `cuboid3d` emits corners rather than positions.
- **Small seg fragments are about half wrong, and nothing available says which half.** On the
  `segtest` frames, 35 pieces of road, sidewalk, building, vegetation, terrain, wall and bus
  are under 1,000 px². Each one was inspected by eye: 11 are clearly wrong (a truck's chassis
  called building, the barrier rail called road), 11 are clearly right (road patches between
  cars, hedges), and 13 can't be decided from the image. Five signals were measured: size,
  shape, the second segmenter's agreement, the panoptic model's score, and how small a piece
  is next to the rest of its region. None separates the two groups. The best cut, under
  500 px², removes 7 wrong pieces and 4 right ones, so the tool keeps them all rather than
  deleting real road along with the noise. Small cars, people, poles and lights are mostly
  real objects far away and are kept too.
- **A dashcam's own reflection can become a lane.** On the dashcam fixture, one of the 8 lane
  polylines is a 13 px stub on a white object reflected from the dashboard into the windshield.
  Two other short stubs (12 and 24 px) are real far-off dashes, and the real right lane line runs
  lower in the frame than the false stub, so neither a length cut nor a bottom band removes the
  fake without removing real lane markings. Delete short stubs near the dashboard by hand.

## Written by

@lto7777777
