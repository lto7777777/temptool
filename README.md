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
- **Body:** each R joint is on the image's right of its L twin, and no two visible joints
  share a spot.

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

**Shapes are written `source=manual`.** The jobs are samples that students learn from, so
the canvas should not tag every object "(AUTO)". `--source auto` brings the tag back. A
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
| `seg` | mask2former-large-cityscapes-panoptic | pushed to job 1020 and read back from the server |
| `bbox` | dronefreak/bdd100k-yolo11m | adapter verified with trusted COCO weights; the default model is refused until `--trust-weights` |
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

Nine tasks produce **shapes**; `tracking` produces **tracks**, which are a different array of
the same payload. The offline regression is
`seg 162 | drivable 3 | lane 8 | bbox 40 | face 2 | hand 4 | pose 2 | cuboid3d 4 | tracking 10 |
skeleton 2 | segmask 87 | faceskel 14`.
A change in any of those numbers is something to investigate, not something to write down as
the new expectation.

Run it with `python regress.py`. That script exists because this line used to be prose with no
command behind it: reconstructing the eight invocations took six attempts, and four of the ones
in the notes were wrong (`lane` needs `--lane-label`, `face` and `hand` need `--point-label`,
`cuboid3d` needs `--ignore-bottom 0.10`, and `bbox 40` is `yolo11n`, not `yolo11s`, which gives
52). The fixtures live in `fixtures/` for the same reason — they used to sit in a per-session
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

`bbox` runs its registry judge, `yolo11s.pt`, by default. A box the judge also finds (same class,
IoU of at least 0.5) gets score 1.0, and one it does not find gets 0.4. On the `segtest` frames,
with `yolo11n` proposing, 4 of 40 boxes landed in review and all 4 needed fixing: an SUV called
bus, the roof of a bus called car, a "bus" over an empty median, and a real pedestrian boxed from
the head to the waist only. Three of the four had confidences between 0.62 and 0.67, so no
confidence cut would have found them. Nothing is deleted. `--min-agreement 0.5` deletes the
unconfirmed boxes instead, and on these frames that also deletes the real pedestrian. The judge
adds about 0.15 s to a 3-frame run, and `--ensemble ""` turns it off.

What it cannot catch is a mistake both detectors make: both put two people standing close
together into one box, so that box is confirmed. A class the judge has no name for gets no score
rather than a review flag, and a judge that is the same model as the primary is left out, since
it could only agree.

Checking boxes against the segmenter was the first idea, and it did worse. It caught the same
three wrong boxes but also flagged five real ones (small blurred cars, and a bus Mask2Former left
unlabelled), and it costs a segmentation model per frame.

**The detector matters more than the judge.** `yolo11s` finds 15 real objects on these frames
that `yolo11n` misses, mostly parked cars, and gets the SUV's class right, at the cost of one
oversized bus box. A missed box has to be drawn from scratch, so prefer `--model yolo11s.pt`. The
default judge is then the same model and is left out, so those boxes carry no review score.
Having the better detector and review scores at once needs a judge stronger than `yolo11s`, and
no such weights are on this machine.

**On BDD dashcam footage the 0.25 default misses most vehicles.** On the three BDD100K frames in
the Day 3 lab, `yolo11s` at `--conf 0.25` boxes about one visible vehicle in five, and `yolo11n`
does no better. Both models score most distant and parked cars between 0.10 and 0.25. Every box
in that band was looked at on six frames. On the three BDD frames all 7 were real cars, and
`--conf 0.10` lifts recall there to about three vehicles in five. On the three `segtest` frames,
which include an elevated highway and a night street, 17 of 24 were right. The wrong ones were
a pole and a bus shelter called bus, two median planters called car, a person called car and a
driver seen through a bus windscreen. That is the pole-called-person failure this tool works to
avoid, so the default stays at 0.25. On dashcam footage, pass `--conf 0.10` if your team checks
every box anyway. The real fix is a detector trained on BDD, such as the registry default, which
needs `--trust-weights`.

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
| `cuboid` | cuboid3d, 2D layout only | the 3D layout exists in `cvatkit` but no adapter writes it |
| `ellipse` | nothing | not built |
| `mask` | segmask | — |
| `skeleton` | skeleton | — |
| `shapes[]` | every task but `tracking` | — |
| `tracks[]` | `tracking` | — |
| `tags[]` | nothing | no image-level classification |

Nothing here has been scored against ground truth, because none exists. Correctness is
still for a human to judge in CVAT.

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

**No adapter emits the 3D layout yet.** Converting a monocular detection from the camera
frame into point-cloud coordinates needs a camera-to-LiDAR extrinsic that no data here
supplies, and a guessed transform would put confidently wrong boxes into a real job. So
`annotate.py` refuses *every* task against a 3D job rather than writing the wrong geometry.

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
the BDD100K detector, which is the best model available for the bbox task on this data and
also an individual's `best.pt` with no safetensors alternative. That trade is yours, not the
tool's.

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
- `style` is `solid` unless the lane model returned the dashes separately, which it rarely
  does, so dashed lines are usually mislabelled.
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
