# auto-annotate: update log

auto-annotate pre-annotates CVAT jobs (2D shapes, skeletons, faces, road elements, and 3D cuboid
tracks for LiDAR jobs) so that annotators correct drafts instead of drawing from nothing.

Newest entries are at the top. Entries marked "not published" were done or measured locally and are
not in this repository's history.

Rule: every change to the tool, and every new measured result about it, gets an entry here with the
date, what changed, why, the measured effect, and the files or commit.

## Current state (2026-12-10)

**Default `lidar3d` run** (no extra flags):

- Detector: CenterPoint (pillar 0.2) fine-tuned on single nuScenes sweeps, keyframes plus the sweeps
  between them (`models/centerpoint_02pillar_1sweep_ftsw_nus_20261201-c3bbccf5.pth`, pinned by
  SHA-256). Falls back to the keyframe-only fine-tune, then to the published checkpoint, when a file
  is missing.
- Score floors: vehicle 0.60, barrier 0.55, pedestrian 0.65. Two_wheels is not written.
- Second opinion: PointPillars (FPN) must see each vehicle and barrier track.
- Linking: a track starts at score 0.30 and continues down to 0.15; gaps of up to 5 frames are
  filled.
- Output: a cuboid on every frame, pushed as `source=auto`. A push into a job that already holds
  work is refused unless `--allow-nonempty-job` is given.

**`--lidar-bevfusion`** (off by default):

- Switches on one measured combination as a whole: the LiDAR-only branch of BEVFusion (voxel 0.075)
  fine-tuned on single sweeps, fused per sweep with PointPillars, linking at 0.15 / 0.12, floors
  vehicle 0.55, barrier 0.40, pedestrian 0.45, two_wheels 0.45, the phase-2 clean-up, and sparse
  keyframes.
- Needs `spconv` in its own virtual environment (`.venv-spconv`, created with
  `--system-site-packages`) and a CUDA GPU. Without either, the run stops with a one-line message
  before any frame is read.
- The weights are not in git: `models/` is git-ignored, and the nuScenes-derived weights are
  non-commercial and must stay out of public repositories.

**Measured results** (nuScenes val, split by scene into a calibration half and a test half of 75
scenes each):

| Detector | mAP, calibration half | mAP, test half |
|---|---|---|
| CenterPoint pillar, sweep fine-tune (shipped default) | 0.4617 | 0.4624 |
| CenterPoint voxel 0.075, one-sweep fine-tune | 0.5227 | 0.5179 |
| BEVFusion LiDAR-only, one-sweep fine-tune | 0.5501 | 0.5469 |

| Test half, whole tool replayed | Per-track correction actions | Frame-level cost | Matched 3D IoU | Overlapping track pairs |
|---|---|---|---|---|
| Shipped tool (default run) | 32,286 | 36,353 | 0.625 | 131 |
| Voxel CenterPoint + phase-2 pipeline | 29,228 (-9.5%) | 34,729 | 0.660 | 20 |
| BEVFusion + phase-2 pipeline | 29,193 (-9.6%) | 34,492 | 0.672 | 7 |
| BEVFusion + pipeline + tuned link (`--lidar-bevfusion`) | 28,928 (-10.4%) | 33,830 | 0.668 | 17 |

How to read it: per-track actions count the fewest annotator actions needed to fix the output in
CVAT (an annotator who never wastes an action, not a timed person). Drawing the same test half from
scratch takes 31,643 actions. Frame-level cost is 0.3 per delete + 1 per add + 0.5 per edit, frame
by frame. The pipeline rows write sparse keyframes and are counted sparse; counted dense on both
sides, the flag's gain is 8.9% (29,427). A timed test with annotators has not been run.

## Log

### 2026-12-15

- Added an opt-in score side channel to the lidar3d adapter (commit bd37363). When the caller sets
  `a.lidar_scores` to a list, the adapter appends, for every CVAT track it writes, the detector score
  on each frame of that track (`None` on a frame filled across a missed detection). The command line
  never sets it, so its output is unchanged. The team's web demo server already used this patch on
  its own copy of `annotate.py`; carrying it here means a plain copy of this repository no longer
  breaks the demo's local API.
- Fixed the test that checks every argument an adapter reads exists in `localcheck`: it now treats
  `lidar_scores`, like `joint_ids`, as read with a default. The demo's copy of the test failed on
  this. 680 tests pass; all 20 regression cases match their baselines.

### 2026-12-10

- Long trucks: measured two fixes and kept both out of the tool (decision: leave `--lidar-bevfusion`
  as published).
  - The problem: on job 2801 a parked truck of about 13 m with a box body gets no box with the flag.
    The detector sees it only as low-scoring construction_vehicle and trailer pieces (0.33, 0.24,
    0.19), all under the vehicle floor 0.55. The default run splits it into a 4.8 m "Trailer" and a
    7.3 m "Construction_vehicle", both wrong under the guideline (a box-body truck is a Truck, a towed
    container is a Trailer; Construction_vehicle is only cranes, excavators, bulldozers, rollers and
    drilling rigs). On the test half, pre-labels for every large class already cost about as much as
    drawing from scratch (Truck 2,648 vs 2,625, Trailer 794 vs 766, Bus 498 vs 479,
    Construction_vehicle 332 vs 328).
  - Tried (calibration half only): a separate floor for Truck, Bus, Trailer and Construction_vehicle
    (0.15 to 0.65), and a rule that joins collinear pieces into a Truck head plus a Trailer, into one
    Truck, or relabels them. With the old values the experiment reproduced 28,218 exactly.
  - Result: no setting lowered per-track actions below 28,218. Lower floors cut frame-level cost by up
    to 2.1% but raised per-track actions by up to 0.4%. The only setting that covers the job 2801
    truck as the guideline asks (floor 0.30, join gap 4 m: Truck 6.0 m + Trailer 8.5 m) needs 142 more
    actions (+0.5%), raises overlapping pairs from 14 to 24, makes truck pre-labels cost more than
    drawing (2,142 vs 2,078), and had its gap fitted to that one truck. It was never scored on the
    test half.
  - Why it stays off: per-track effort was the deciding measure set before the results; the evidence
    for the covering setting is one truck; and it would put a checked, published build at risk for a
    change that measure rejects. A rough box on a 10-15 m vehicle nearly always needs correcting, so
    the flag leaves long trucks for the annotator. What could change this: the mentor weighting
    guideline-complete labels above effort, or a timed test with annotators showing rough truck boxes
    are quicker to fix than to draw.
  - README: the `--lidar-bevfusion` caveats now say this, and the CVAT interpolation caveat is marked
    as checked.
- Tested the whole tool on a local CVAT (v2.82.0), not on the course server. Job 2801's 40 frames
  went into new point-cloud tasks; the tool pushed into them with `--job ... --push`; every frame was
  read back with a "Datumaro 3D 1.0" export, which holds CVAT's own box on every frame, including
  the frames it interpolates between keyframes.
  - All 20 offline regression cases (every task, not only lidar3d) match their baselines.
  - Default run: 73 tracks pushed and 73 read back, 620 shapes, `source=auto`. All 620 exported boxes
    equal the tool's boxes within the export's two-decimal rounding (at most 8 mm, 0.005 rad).
  - `--lidar-bevfusion`: 47 tracks written as 325 keyframes for 449 boxes. CVAT gives back all 449
    boxes, none missing and none extra. Rebuilt from the keyframes CVAT read back with the tool's
    model of CVAT's interpolation (centre and size linear, yaw the short way round, held after the
    last keyframe), every exported box matches within the export rounding (at most 7 mm, 0.005 rad).
    So CVAT interpolates 3D cuboid tracks the way the sparse-keyframe count assumes; yaw does not
    spin across the 0/2-pi boundary.
  - Against the tool's own per-frame boxes, the interpolated frames differ by up to 0.17 m in centre
    and 0.017 rad in yaw. That is by design: keyframes are dropped while every frame stays within
    0.15 m (xy), 0.15 m (z), 0.10 m (each side) and 5 degrees of the detector's box. All 449 boxes are
    within that tolerance (the worst uses 99% of it).
  - A full run with the flag (download, detect, push) took 20-32 s for the 40 frames.
- Published `--lidar-bevfusion` (commit da0fae3). New files `bevfusion3d.py` and `pipeline3d.py`;
  changes to `annotate.py`, `requirements.txt`, `test_geometry.py` and `README.md`. The weights file
  stays local (`models/` is git-ignored).
- Fixed before publishing, found by running the tests on a clean copy without weights: the early
  weights-file check from 2026-12-09 broke one test on a fresh clone. The check moved to
  `bevfusion3d.require_weights`, and a test for the missing-weights case was added. 680 tests pass
  (5 skipped on the clean copy, which has no weights); regression `lidar3d 73`; the flag's fixture
  run gives 47 tracks that pass validation.
- Added this update log.

### 2026-12-09

Not published until 2026-12-10.

- Measured the voxel CenterPoint fine-tune inside the tool, by replaying the tool from detection
  caches with its detections swapped in (`phase2/swap_cache.py` checks every cloud against the
  cache's SHA-256). Score floors were chosen on the calibration half by per-track actions
  (`phase2/v6_floors.py`). Rule fixed before any test number: take the per-group choice, or the
  setting that keeps pedestrians if it is within 0.5% of it.
  - Voxel alone with its best floors: 29,950 (-7.2%) on the test half, but only by switching
    pedestrians off. Not taken.
  - Voxel + phase-2 pipeline, floors v0.65 / b0.50 / p0.60 / t0.60: 29,228 (-9.5%), frame cost
    34,729 (-4.5%), bootstrap 95% interval [-3,829, -2,323]. Pedestrians kept (cost of keeping them
    about 0.4% on calibration).
- Finished the BEVFusion one-sweep fine-tune (6 passes). Calibration mAP by pass 0.5272, 0.5360,
  0.5434, 0.5462, 0.5491, 0.5501. Test mAP 0.5469.
- BEVFusion + pipeline, floors v0.55 / b0.40 / p0.40 / t0.45: 29,193 (-9.6%), frame cost 34,492, IoU
  0.672, 7 overlapping pairs, 44% fewer phantom boxes than voxel. Paired against voxel: -35 actions,
  95% interval [-354, +278], a tie on the main metric.
- Tuned the tracker's link thresholds for BEVFusion on the calibration half (`phase2/v7_link.py`).
  Why: BEVFusion scores run lower than the pillar's, and the start / floor values 0.30 / 0.15 were
  set for the pillar. At 0.30 / 0.15 the hook reproduces the stored result exactly (28,532). Best:
  start 0.15, floor 0.12 (28,219); floors re-chosen with it gave pedestrian 0.45 (28,218).
- Test half, scored once: 28,928 (-10.4%), 95% interval [-4,200, -2,595] from a re-check with 10,000
  scene resamples (the run's own 1,000-resample bootstrap gives [-4,164, -2,594]); frame cost 33,830 (-6.9%);
  IoU 0.668; 17 overlapping pairs. Against BEVFusion with the default link: -265 [-424, -131], but
  phantom boxes up 28% (3,387 to 4,326) and missed boxes down 1,489.
- Caveats recorded with the result: the decision to tune the link was made after the test half
  showed a tie, so the test half is no longer an untouched holdout for this choice; the exact link
  pair is a noise-level pick; the voxel pipeline never got link tuning.
- Measured detection speed (80 keyframes, RTX 4060 Laptop, median): pillar 34 ms, voxel 63 ms,
  BEVFusion 51 ms; peak GPU memory 202 / 227 / 240 MB.
- Ported the combination into the tool behind `--lidar-bevfusion`. Gates, all passed on the final
  code:
  - Flag off: 679 tests pass, regression `lidar3d 73` unchanged, both replay checks equal the stored
    baseline.
  - Flag on: the tool replay equals the stored calibration (28,218) and test (28,928) results on
    every number.
  - Live detection on 2 calibration scenes gives the same 1,305 boxes, frames and classes as the
    cache; values differ by GPU rounding (up to about 7 mm, 0.001 score, 0.07 rad yaw on a few
    boxes) that changes run to run.
  - Offline fixture run with the venv: 47 tracks, all pass validation. System Python with the flag
    stops with a clean `spconv` message.
- Review fixes: CUDA check (also catches an empty `CUDA_VISIBLE_DEVICES`), non-default
  `--lidar-min-boxes` refused with the flag, early weights-file check, clean message on a
  keyframe-selection error, README caveat on keyframe-selection time (grows with the cube of track
  length: 0.02 s for 40 frames, 16 s for 400).
- Corrected two percentages that had been divided by the from-scratch count instead of the tool's
  32,286: BEVFusion with the default link is -9.6% (printed -9.8%), with the tuned link -10.4%
  (printed -10.6%). The voxel -9.5% was already right.
- Open: CVAT's rotation interpolation between sparse keyframes is not yet checked on a CVAT server.

### 2026-12-08

Not published.

- Rebuilt two stronger detectors in plain PyTorch with strict weight loading: CenterPoint voxel
  0.075 and BEVFusion LiDAR-only (TransFusion-style head). On nuScenes mini at 10 sweeps: voxel
  0.6485, BEVFusion 0.772 (pillar 0.5947).
- At one sweep with published weights on the val halves: voxel 0.3703 / 0.3806, BEVFusion 0.4883 /
  0.4881 (calibration / test). The shipped pillar fine-tune is 0.4617 / 0.4624, so both needed
  one-sweep fine-tuning.
- Voxel one-sweep fine-tune, 6 passes, 10 h 35 min. Calibration mAP by pass 0.4850, 0.4990, 0.4979,
  0.5128, 0.5224, 0.5227. Test 0.5179: the first detector past the 0.5 mark at one sweep. At the
  pillar's old floors it added far too few boxes (adds 23,638), so floors had to be re-chosen (done
  2026-12-09).
- Started the BEVFusion one-sweep fine-tune.

### 2026-12-07

Not published.

- Checked a teammate's two claims about the tool.
  - Lower gap fill: shipped linking bridges up to 5 missed frames. Filled boxes are 14.8% of written
    boxes on the test half, 82.8% of them phantoms, and 93.3% of overlapping cuboid pairs involve
    one. Bridging only 1 missed frame (gap2, chosen on calibration): phantom boxes -44%, frame-level
    cost -4.9%, overlapping cuboids frame by frame 2,534 to 616, but per-track actions only -0.2%
    (interval holds zero). Not adopted on its own.
  - "Ten sweeps make pedestrians worse": every way of feeding sweeps wrongly reproduces it (job
    keyframes stacked as sweeps, time lag zeroed, no ego-motion compensation). Done properly, 10
    sweeps beat 1 sweep, but against the shipped one-sweep fine-tune (mini mAP 0.584) the gain is
    about 0.01. A CVAT job holds 2 Hz keyframes only, so 10-sweep input is not available from the
    job itself.
- Set up `.venv-spconv` (spconv-cu124 2.3.8) and fetched the published CenterPoint voxel 0.075 and
  BEVFusion LiDAR-only checkpoints from the official model zoo (sizes and SHA-256 prefixes checked).

### 2026-12-04

Not published.

- Built the phase-2 harness: detections and ego poses cached once per half, then the tool's
  post-detection steps replayed on CPU per variant. Gate before any variant counted: the replay
  reproduces the stored tool run (test frame cost 36,352.7, 3,986 tracks, 131 overlapping pairs;
  per-track 32,286). Passed on both halves.
- Rule for keeping a variant: fewer per-track actions than the shipped tool on calibration and on
  test, matched 3D IoU down by no more than 0.005. Settings chosen on calibration only; test scored
  once.
- Four variants, all pass (test per-track change):
  - V1 sparse keyframes, tolerance tau0.5: 31,969 (-317).
  - V2 offline clean-up (static tracks at one centre, short low-score tracks left out): 31,823
    (-463).
  - V3 box size from the 3 best boxes, nearest corner anchored: 32,055 (-231); the only one that
    also lowers frame cost.
  - V4 CenterPoint + PointPillars fusion per sweep (IoU 0.5, weight 0.5): 30,892 (-1,394), first
    ratio to scratch under 1 (0.976).
- Assembled all four. First test run refused by the scorer's reconciliation check: three one-box
  barrier tracks ended just past the 30 m range after the static rewrite. Added a range guard (no
  free parameter) as setting final_rangefix. Test: 30,292 (-1,994, -6.2%), 95% interval [-2,505,
  -1,535], IoU +0.034, tracks 3,986 to 2,289, overlapping pairs 131 to 23. Frame-level cost rises
  (+436.7) because far fewer tracks are written.
- Measured the fusion's effect on mAP: test 0.4628 against 0.4624. The fusion and clean-up do not
  move mAP; the 0.5 mark needs a stronger detector or more input.
- Started porting the assembled pipeline into the tool behind a flag; paused part-way and the tool
  restored to its tested state (653 tests, regression 73). Superseded by the 2026-12-09 port, which
  includes this pipeline.
- Results: `cuboid3d_eval/training/out/phase2/summary.md`.

### 2026-12-03

- Mentor feedback on the N1-01A pre-label work: tool labels must be marked auto; the camera review
  sends crops to a third-party API, which is not acceptable for customer data; correction effort
  must be compared against labelling from scratch; a detector under 0.5 mAP is not enough, so
  survey, experiment and assemble a multi-step pipeline.
- `lidar3d` pushes as `source=auto`; every other task stays `source=manual`; an explicit `--source`
  wins. Commit `ec5001d`. 653 tests pass.
- The camera review (`--lidar-review`) stays in the code, off by default and outside the N1-01A
  pipeline.
- Added a per-track effort count (`track_effort.py`). Not published. On the test half: from scratch
  31,643 actions; the shipped tool's dense output 32,286 (1.020 times scratch); the same output
  interpolated between keyframes 28,472 (0.900). Why dense output costs more: the size is locked per
  track and 74.9% of written boxes on covered frames fall outside the edit tolerance, so many
  objects are cheaper to redraw. This count became the main metric for phase 2.
- Wrote the phase-2 plan from a source survey (annotation-time literature, stronger detectors,
  sequence methods, CVAT mechanics).

### 2026-12-02

Not published. Not adopted.

- Trained a longer CenterPoint run (6 more passes from the sweep fine-tune, lower learning rate,
  weight averaging). Calibration mAP stayed between 0.462 and 0.467 by pass (shipped 0.4617): no
  clear gain.
- Tried mirrored detection (each sweep detected four times, mirrored in x and y, then averaged).
  With the shipped weights and floors on the test half: frame-level cost 36,352.7 to 35,312.9
  (-2.86%), phantoms -19.5%, misses +3.7%. On CPU it costs 3.7 times the detection time. Left out of
  the tool; no weight swap recommended.

### 2026-12-01

- Default `lidar3d` weights: CenterPoint fine-tuned on all 28,130 nuScenes training keyframes, one
  sweep each, with floors raised by 0.10 (vehicle 0.60, barrier 0.55, pedestrian 0.65). Commit
  `69496ae` (this state was made locally on 2026-11-30). On 75 held-out scenes through the tool:
  correction cost 39,698 to 36,986, phantom boxes 28,056 to 18,861. Regression `lidar3d` 95 to 78.
- Default changed again to the fine-tune trained on keyframes plus 54,860 sweeps between them,
  labelled by interpolating boxes of objects annotated on both neighbouring keyframes. Same floors.
  Against the keyframe fine-tune: correction cost 36,986 to 36,353, phantoms 18,861 to 17,469,
  missed objects 17,291 to 17,086, detector mAP 0.448 to 0.462 (calibration 0.4617, test 0.4624).
  The keyframe fine-tune stays pinned as the fallback. Regression 78 to 73. Commit `301ef6d`.
- Fresh-clone test of `301ef6d`: 651 tests pass, regression `lidar3d 73`.
- Measured where the remaining cost sits (`diagnose_tool.py`, test half): adds 47%, edits 39%,
  deletes 14%. Edits fail mostly on length, then centre and heading. Static tracks written at one
  place made it worse (+5.6% in a 2-scene smoke run) at that point.

### 2026-11-30

Not published until 2026-12-01.

- Fetched nuScenes (mini first, then the trainval metadata and the LiDAR keyframes of all 850 scenes
  by streaming, about 10% of each archive read) and later the 54,860 intermediate training sweeps.
  Licence CC BY-NC-SA 4.0: derived weights stay non-commercial and out of git.
- Phase 1 measurement before any training (published CenterPoint, 4 val scenes of mini): 10 sweeps
  mAP 0.595, 1 sweep 0.465, 1 sweep with a BatchNorm refresh 0.324. A CVAT frame carries one sweep,
  so the gap was real and training was worth building. The scorer matches the official devkit
  (0.5879 both).
- Built the fine-tune trainer (`cp_train.py`). A pilot on mini's 6 training scenes made mAP worse
  (0.465 to 0.430): too little data. On 2 trainval parts: test mAP 0.326 to 0.414.
- Fine-tuned on all 700 official training scenes (28,130 keyframes). Test half mAP 0.339 to 0.448;
  every class up.
- Built the tool-level evaluation (`tracker_eval.py`): runs the unchanged `lidar3d` adapter on the
  val scenes and scores the written cuboids. Fixed the scorer before quoting numbers: barriers are
  written long side first, so they are now compared in both equivalent descriptions.
- Result, test half: published at the old floors 39,697.8 to fine-tune at floors +0.10 36,985.8
  (-6.8%); phantoms -32.8%; overlapping pairs 219 to 138; matched 3D IoU 0.601 to 0.623. Approved
  and swapped into the tool (published 2026-12-01).
- Per-group floor re-fit: -0.1% on the test half (noise) and it dropped a real barrier on job 2801.
  Not adopted.
- Fine-tuned PointPillars as the second opinion: test mAP 0.286 to 0.328, but at tool level a tie
  (+0.03%). The published PointPillars stays.

### 2026-11-26

- `lidar3d` stops a push into a job that already holds tracks, shapes or tags, before frames are
  fetched or a model runs; every run prints what the job holds. `--allow-nonempty-job` overrides.
  Why: the tool only adds, so a push into a non-empty job lands on top of existing work. Commit
  `dec16f7`.
- One track per object: CenterPoint removes duplicates only within each head, so one van could
  become a Car track and a Truck track. Boxes of one group in one sweep overlapping by more than 0.3
  footprint IoU now count as one object. Job 2801: overlapping pairs 11 to 1, written tracks 106 to
  95. Commit `9ab3ef1`.
- Chose the team topic N1-01A (pre-label cuboids with a pretrained 3D detector, nuScenes data;
  metrics: time per cuboid against manual, % kept / edited / deleted, 3D IoU against ground truth).
- Not published: `track3d.heading()` keeps the detector's nose instead of turning a moving track to
  its path (the guideline says a reversing car still faces its bonnet); `nusc2cvat.py` (nuScenes box
  to CVAT cuboid) and `score3d.py` (3D IoU and matching), each with hand-computed tests. These sit
  in the working copy only.
- Checked job 2801's coordinate frame from the recording car's own motion: true nuScenes LIDAR_TOP
  (+y forward, +x right). No 180-degree fault in the pushed tracks.

### 2026-11-25

- Added the `lidar3d` task: 3D cuboid tracks for point-cloud jobs (built and dry-run 2026-11-23 to
  11-24). Commit `291f0c9`.
  - CenterPoint (pillar 0.2, nuScenes) proposes boxes on each sweep; `track3d.py` aligns sweeps to
    remove the recording car's motion and links boxes into tracks; each track gets one size, a
    heading, gap fills, and cuboids standing on the detector's bottom.
  - Guideline rules applied: eight labels, per-class ranges (vehicles 50 m, pedestrians and
    two-wheelers 40 m, barriers 30 m), a new track when an object returns to range, outside shapes
    at track ends.
  - Measured on job 2801 with 94 tracks judged by eye: vehicles 20 of 28 judged real, barriers 19 of
    21, pedestrians 3 of 5. Two_wheels switched off: 0 of 10 judged right. A vehicle needs 3 boxes
    unless it touches a sequence edge.
  - PointPillars (FPN, nuScenes) must also see each vehicle and barrier track. On job 2801 it
    dropped 5 of 111 tracks, all judged wrong but one. Found on the way: PointPillars' fourth point
    feature is the point's age, not intensity.
  - Both networks rebuilt in plain PyTorch, loaded with `strict=True` after a SHA-256 check.
  - Tried and dropped: two sweeps per frame (lost real tracks, recovered no misses).
- Made the camera review (`--lidar-review`) an optional add-on: its packages moved to
  `requirements-review.txt`; each user brings their own key, read from their environment or a hidden
  prompt; no key is stored or shipped, and a test checks that no file holds one. Commit `c13a2d6`.
- Ego motion: a weak first alignment step at the start of a sequence is retried from the next step's
  motion. On a road lined with walls the first step had slid short (0.85 m, 12% matched, about 2.6 m
  expected); after the fix 2.59 m, 53% matched. Job 2801 unchanged. Commit `537b0d9`.
- Test suite 642 tests; regression `lidar3d` 111 to 106 (second opinion).

### 2026-11-20

- Day 11 road demo (`demo_day11.py`, page in `demo_day11_ui.py`): lanes, drivable areas, traffic
  lights and signs in the Day 11 schema. A segmenter gives a second opinion (`roadscene.py`); a sign
  is drawn only when a second segmenter agrees. Labels match with a space or an underscore. Drivable
  polygons smoothed per region. The page's server binds to localhost, refuses requests from other
  sites and accepts only the image sets it lists. Commit `d0137d9`.
- Faces: a head crop that finds no face is retried turned by 20 and 40 degrees; a face breaking a
  guideline rule is refitted when a 2x copy or head crop gives the same face with fewer rules
  broken; the ledger records how each face was made. Commit `a64370d`.

### 2026-11-19

- Shapes pushed as `source=manual` (no AUTO tag on the canvas) and tracked in a local ledger (ids
  and hashes only, git-ignored), so `--clear` removes only the tool's own unedited shapes. Commit
  `d69fec4`.
- `--report FILE`: sorts every frame into empty / suspect / incomplete / ok with a CVAT link and
  what to fix (`framecheck.py`). Head-crop faces that break a shape rule are dropped. Commit
  `5ccb3b4`.
- Pose: each R joint placed on the image's right of its L twin, as the HumanPose-17 guideline asks.
  Faceskel keeps only the largest face per frame, as the Face Landmark-50 guideline asks. Commit
  `828fea5`.

### 2026-11-18

- Works on any CVAT job, not only jobs starting at frame 0: frames fetched by CVAT frame number,
  shapes mapped back just before the push, deleted frames skipped. Before, a second-part job failed
  to read frames (HTTP 400) and would have written to the wrong frames. Commit `e690691`.
- Head-crop review frames named by CVAT frame number. Commit `ab6e1b3`. README fix. Commit
  `6710e81`.

### 2026-11-17

- New `faceskel` task for jobs whose face labels are seven region skeletons with 50 numbered points.
  Measured against the job's reference shapes: 6.9 px mean, 12.6 px worst error on faces 56-159 px
  wide. Commit `a28c564`.
- Skeleton pushes now bind the job's real sublabel ids (before, placeholder ids would have been
  sent).
- `--head-crop`: looks again inside a crop around each head, turned upright first. Face recall on
  ten reference frames 7 of 10 to 10 of 10. Off by default.
- Fixed a `NameError` that made the tracking task crash on start; added a test that checks every
  adapter for undefined global names.
- Added `--hidden`, `--skip-annotated`, `--frames` and `--clear-frames`.

### 2026-11-16

- First publication. Eleven tasks: seg, segmask, bbox, tracking, drivable, lane, pose, skeleton,
  face, hand, cuboid3d. Shapes not backed by a second check get score 0.4, so CVAT's Score < 0.5
  filter lists them first. A guided mode (no arguments) reads the job's labels, offers only the
  tasks the job can take, previews frames and asks before pushing. Commit `b497b7b`.
- bbox kept no person boxes on jobs whose label is called "person" instead of "pedestrian". Fixed;
  on five 24-frame jobs boxes rose from 657 to 1,173, all added ones persons. Commit `133a9ca`.

### 2026-11-12 to 2026-11-15

Before publication.

- Built locally as a single-purpose segmentation pre-labeller, then generalised into one task-routed
  tool sharing a CVAT client (`cvatkit.py`), with a second model voting on each task's output.
- Settled the CVAT 3D cuboid layout (centre position, full scale, yaw sign) on a local CVAT; added
  tests, `--dry-run`, and a regression script (`regress.py`).
- Quality loop on 2D labels: second-detector review of boxes, recovered missed persons, outlines in
  CVAT's pixel convention.

## How to add an entry

Add a new dated heading at the top of "Log" (or add bullets under today's heading if it exists).
Update "Current state" when a default, a flag or a headline number changes. Give numbers with the
half or job they were measured on, and the before and after values. Name the commit when the change
is published; write "Not published" otherwise.

```
### YYYY-MM-DD

- What changed (tool behaviour, default, flag, or a new measurement).
  Why: the problem or question behind it.
  Effect: measured numbers, before -> after, and where they were measured.
  Files / commit: `file.py`, commit `abc1234` (or "Not published").
```
