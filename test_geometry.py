#!/usr/bin/env python3
"""Offline tests for the geometry and the CVAT shape layouts.

    python -m unittest test_geometry -v

No network, no credentials, no models: everything here is arithmetic and dict
building, so it runs in under a second and cannot be blocked by a server being
down.

Why this file exists. All of this was checked once, by hand, at a shell prompt,
and the results went into a notebook. A number in a notebook is a historical
observation, not a test: it cannot fail when someone changes the code. The
expected values below were hand-computed and are written out as literals on
purpose, because a test that recomputes the expectation the way the code does
would agree with a broken implementation.
"""
import io
import math
import unittest

import numpy as np

import annotate as an
import cvatkit as ck
import pcd3d as p3


def _cyl(centre, axis, radius, length, n, seed=0, noise=0.0):
    """Points on the lateral surface of a finite cylinder.

    Written out here rather than imported from pcd3d, so that a bug in the
    code under test cannot also generate the expectation and agree with
    itself.
    """
    rng = np.random.default_rng(seed)
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    tmp = (np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9
           else np.array([1.0, 0.0, 0.0]))
    u = np.cross(axis, tmp)
    u = u / np.linalg.norm(u)
    v = np.cross(axis, u)
    t = rng.uniform(-length / 2.0, length / 2.0, n)
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    r = radius + (rng.normal(0.0, noise, n) if noise else 0.0)
    return (np.asarray(centre, dtype=float) + t[:, None] * axis
            + (r * np.cos(phi))[:, None] * u
            + (r * np.sin(phi))[:, None] * v)


def _flat_scene(seed=0, with_pipe=True):
    """A dominant floor plane, optionally with one pipe lying on it."""
    rng = np.random.default_rng(seed)
    n = 3000
    floor = np.column_stack([rng.uniform(0.0, 0.20, n),
                             rng.uniform(0.0, 0.20, n),
                             rng.normal(0.0, 0.0003, n)])
    if not with_pipe:
        # A raised rectangular slab: three flat faces, no curvature anywhere,
        # so nothing here is a cylinder of any radius.
        m = 900
        a, b = rng.uniform(0.0, 1.0, m), rng.uniform(0.0, 1.0, m)
        face = rng.integers(0, 3, m)
        slab = np.zeros((m, 3))
        for k in range(m):
            if face[k] == 0:
                slab[k] = (a[k] * 0.10, b[k] * 0.06, 0.040)
            elif face[k] == 1:
                slab[k] = (a[k] * 0.10, 0.0, b[k] * 0.040)
            else:
                slab[k] = (a[k] * 0.10, 0.06, b[k] * 0.040)
        return np.vstack([floor, slab + np.array([0.05, 0.07, 0.0])])
    pipe = _cyl((0.10, 0.10, 0.015), (1.0, 0.0, 0.0), 0.015, 0.12, 1200,
                seed=seed + 1)
    return np.vstack([floor, pipe])

# A 1280x720 frame at the default 81 degree field of view.
#   f = (1280/2) / tan(81/2 deg) = 640 / tan(40.5 deg) = 749.344
F = 749.344
P = an.intrinsics(1280, 720, 81.0)


class Intrinsics(unittest.TestCase):
    def test_focal_length_matches_hand_computation(self):
        self.assertAlmostEqual(float(P[0][0]), F, places=2)
        self.assertAlmostEqual(float(P[1][1]), F, places=2)

    def test_principal_point_is_the_image_centre(self):
        self.assertEqual(float(P[0][2]), 640.0)
        self.assertEqual(float(P[1][2]), 360.0)

    def test_impossible_fields_of_view_are_refused(self):
        # Each of these used to pass silently. 0 raised an opaque
        # ZeroDivisionError; 180 gave f = 4e-14; negative and >180 gave a
        # NEGATIVE focal length, mirroring the image with no sign of trouble.
        for bad in (0.0, 180.0, -30.0, 200.0, 360.0):
            with self.assertRaises(SystemExit, msg="hfov=%r was accepted" % bad):
                an.intrinsics(1280, 720, bad)

    def test_ordinary_fields_of_view_are_accepted(self):
        for ok in (1.0, 60.0, 81.0, 120.0, 179.0):
            an.intrinsics(1280, 720, ok)


class CuboidGeometry(unittest.TestCase):
    """A box 20 m ahead: bottom centre (0, 1.5, 20), w/h/l 1.8/1.5/4.5.

    KITTI camera frame, x right, y DOWN, z forward, so with yaw 0 the box lies
    BROADSIDE: its length runs along the camera's x axis.

    Hand-computed, near face z = 19.1 and far face z = 20.9:
        near u = 640 +/- 749.344 * 2.25 / 19.1 = 551.73 and 728.27
        far  u = 640 +/- 749.344 * 2.25 / 20.9 = 559.33 and 720.67
        top  v = 360            (y = 0 lies on the optical axis)
        near bottom v = 360 + 749.344 * 1.5 / 19.1 = 418.85
        far  bottom v = 360 + 749.344 * 1.5 / 20.9 = 413.78
    """

    XYZ = (0.0, 1.5, 20.0)
    WHL = (1.8, 1.5, 4.5)

    EXPECTED = [
        (551.73, 360.00),   # 0 front-left  top
        (551.73, 418.85),   # 1 front-left  bottom
        (728.27, 360.00),   # 2 front-right top
        (728.27, 418.85),   # 3 front-right bottom
        (720.67, 360.00),   # 4 dorsal-right top
        (720.67, 413.78),   # 5 dorsal-right bottom
        (559.33, 360.00),   # 6 dorsal-left  top
        (559.33, 413.78),   # 7 dorsal-left  bottom
    ]

    def test_corners_match_hand_computation(self):
        got = an.cuboid_corners(self.XYZ, self.WHL, 0.0, P)
        self.assertIsNotNone(got)
        self.assertEqual(len(got), 8)
        for i, (eu, ev) in enumerate(self.EXPECTED):
            self.assertAlmostEqual(got[i][0], eu, places=1, msg="corner %d x" % i)
            self.assertAlmostEqual(got[i][1], ev, places=1, msg="corner %d y" % i)

    def test_index_zero_of_each_edge_is_the_top(self):
        # cvat-canvas cuboid.ts builds fl=[0,1] fr=[2,3] dr=[4,5] dl=[6,7] and
        # treats index 0 of an edge as the top point. Image y grows downward.
        got = an.cuboid_corners(self.XYZ, self.WHL, 0.0, P)
        for edge_top in (0, 2, 4, 6):
            self.assertLess(got[edge_top][1], got[edge_top + 1][1],
                            "edge starting at %d is not top-first" % edge_top)

    def test_near_face_is_wider_on_screen_than_the_far_face(self):
        got = an.cuboid_corners(self.XYZ, self.WHL, 0.0, P)
        near = got[2][0] - got[0][0]
        far = got[4][0] - got[6][0]
        self.assertGreater(near, far)
        self.assertGreater(far, 0)

    def test_four_vertical_edges_each_with_a_top_and_a_bottom(self):
        edges = an.vertical_edges(self.XYZ, self.WHL, 0.0)
        self.assertEqual(len(edges), 4)
        for top, bot in edges:
            self.assertLess(top[1], bot[1])            # y grows downward
            self.assertAlmostEqual(top[0], bot[0])     # a vertical edge
            self.assertAlmostEqual(top[2], bot[2])

    def test_a_quarter_turn_puts_the_length_along_the_depth_axis(self):
        edges = an.vertical_edges(self.XYZ, self.WHL, math.pi / 2.0)
        zs = [e[0][2] for e in edges]
        self.assertAlmostEqual(max(zs) - min(zs), 4.5, places=5)

    def test_anything_at_or_behind_the_image_plane_is_rejected(self):
        for z in (-5.0, 0.0):
            self.assertIsNone(
                an.cuboid_corners((0.0, 1.5, z), self.WHL, 0.0, P),
                "a box at z=%s should not project" % z)

    def test_the_model_centre_becomes_the_bottom_centre(self):
        # The mono3d model reports the box's GEOMETRIC centre. Centred 0.75 m
        # below the optical axis and 1.5 m tall, its bottom is at 1.5 m: the
        # hand-computed box above.
        got = an.model_box_to_bottom((0.0, 0.75, 20.0), self.WHL)
        self.assertEqual([round(float(v), 6) for v in got], [0.0, 1.5, 20.0])

    def test_a_box_centred_on_the_axis_straddles_the_horizon(self):
        # Centred on the optical axis, the box must sit half above and half
        # below the principal row (v = 360). Read as a bottom centre, which is
        # what the first version did, it sat wholly above that row: every
        # cuboid floated half a car's height over its car.
        bottom = an.model_box_to_bottom((0.0, 0.0, 20.0), self.WHL)
        got = an.cuboid_corners(bottom, self.WHL, 0.0, P)
        top_v, bot_v = got[0][1], got[1][1]          # the front-left edge
        self.assertLess(top_v, 360.0)
        self.assertGreater(bot_v, 360.0)
        self.assertAlmostEqual(360.0 - top_v, bot_v - 360.0, places=3)


class ShapeLayouts(unittest.TestCase):
    def test_2d_cuboid_is_sixteen_floats_in_order(self):
        pts = [(float(i), float(i + 1)) for i in range(8)]
        s = ck.cuboid(7, 0, pts)
        self.assertEqual(s["type"], "cuboid")
        self.assertEqual(s["source"], "auto")
        self.assertEqual(len(s["points"]), 16)
        self.assertEqual(s["points"][0], 0.0)
        self.assertEqual(s["points"][15], 8.0)

    def test_2d_cuboid_refuses_the_wrong_number_of_corners(self):
        for n in (0, 7, 9):
            with self.assertRaises(ValueError):
                ck.cuboid(7, 0, [(0.0, 0.0)] * n)

    def test_3d_cuboid_layout(self):
        # bindings.py:2540 writes (position, rotation, scale, seven zeros)
        # and :2328 reads it back the same way.
        s = ck.cuboid_3d(5, 0, [15.0, 0.0, 0.75], [0.0, 0.0, 0.7854],
                         [4.5, 1.8, 1.5])
        p = s["points"]
        self.assertEqual(s["type"], "cuboid")
        self.assertEqual(len(p), 16)
        self.assertEqual(p[0:3], [15.0, 0.0, 0.75])
        self.assertEqual(p[3:6], [0.0, 0.0, 0.7854])
        self.assertEqual(p[6:9], [4.5, 1.8, 1.5])
        self.assertEqual(p[9:], [0.0] * 7)

    def test_3d_cuboid_refuses_triples_that_are_not_triples(self):
        for bad in ([1.0, 2.0], [1.0, 2.0, 3.0, 4.0], []):
            with self.assertRaises(ValueError):
                ck.cuboid_3d(5, 0, bad, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
            with self.assertRaises(ValueError):
                ck.cuboid_3d(5, 0, [0.0, 0.0, 0.0], bad, [1.0, 1.0, 1.0])
            with self.assertRaises(ValueError):
                ck.cuboid_3d(5, 0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], bad)

    def test_the_two_cuboid_layouts_are_not_interchangeable(self):
        # Same shape type, same length, different meaning. Stated here so that
        # anyone tempted to reuse one for the other trips over it.
        flat_2d = ck.cuboid(1, 0, [(0.0, 0.0)] * 8)["points"]
        flat_3d = ck.cuboid_3d(1, 0, [0.0] * 3, [0.0] * 3, [1.0] * 3)["points"]
        self.assertEqual(len(flat_2d), len(flat_3d))
        self.assertEqual(flat_3d[9:], [0.0] * 7)         # 3D reserves a tail
        self.assertEqual(flat_3d[6:9], [1.0, 1.0, 1.0])  # 3D holds a scale here
        self.assertEqual(flat_2d[6:9], [0.0, 0.0, 0.0])  # 2D holds corners


class BoxOverlap(unittest.TestCase):
    def test_iou_hand_computed_cases(self):
        self.assertAlmostEqual(an.iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(an.iou([0, 0, 1, 1], [5, 5, 6, 6]), 0.0)
        # half overlap: intersection 50, union 150
        self.assertAlmostEqual(an.iou([0, 0, 10, 10], [5, 0, 15, 10]), 50.0 / 150.0)
        # contained: intersection 25, union 100
        self.assertAlmostEqual(an.iou([0, 0, 10, 10], [0, 0, 5, 5]), 25.0 / 100.0)

    def test_iou_degenerate_boxes_do_not_raise(self):
        self.assertEqual(an.iou([0, 0, 0, 0], [0, 0, 10, 10]), 0.0)
        self.assertEqual(an.iou([10, 10, 0, 0], [0, 0, 10, 10]), 0.0)


class Ensembles(unittest.TestCase):
    def test_no_judges_means_full_agreement(self):
        # The ensembles RANK rather than delete, so with nobody to disagree the
        # score must be 1.0 and never 0.0, or --min-agreement would silently
        # drop everything the moment judges were left out.
        self.assertEqual(an.judge_box("car", [0, 0, 1, 1], [], 0.5), 1.0)
        self.assertEqual(an.judge_skeleton([(0, 0), (1, 1)], [], 0.25), 1.0)

    def test_judge_box_counts_the_fraction_agreeing(self):
        box = [0, 0, 10, 10]
        agree = [("car", [0, 0, 10, 10])]
        disagree = [("car", [90, 90, 100, 100])]
        self.assertEqual(an.judge_box("car", box, [agree], 0.5), 1.0)
        self.assertEqual(an.judge_box("car", box, [disagree], 0.5), 0.0)
        self.assertEqual(an.judge_box("car", box, [agree, disagree], 0.5), 0.5)

    def test_judge_box_requires_the_same_class(self):
        box = [0, 0, 10, 10]
        other = [("truck", [0, 0, 10, 10])]
        self.assertEqual(an.judge_box("car", box, [other], 0.5), 0.0)

    def test_judge_skeleton_scores_identical_joints_as_one(self):
        pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
        self.assertAlmostEqual(an.judge_skeleton(pts, [[pts]], 0.25), 1.0)

    def test_judge_skeleton_scores_a_distant_skeleton_as_zero(self):
        pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
        far = [(1000.0, 1000.0), (1010.0, 1000.0), (1010.0, 1010.0)]
        self.assertEqual(an.judge_skeleton(pts, [[far]], 0.25), 0.0)

    def test_judge_skeleton_is_size_independent(self):
        # The same shape at two scales, each with a judge displaced by the same
        # FRACTION of its size, must score the same.
        small = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
        small_j = [(1.0, 0.0), (11.0, 0.0), (11.0, 10.0)]
        big = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0)]
        big_j = [(10.0, 0.0), (110.0, 0.0), (110.0, 100.0)]
        self.assertAlmostEqual(an.judge_skeleton(small, [[small_j]], 0.25),
                               an.judge_skeleton(big, [[big_j]], 0.25),
                               places=5)


class Taxonomy(unittest.TestCase):
    def test_every_mono3d_class_maps_to_a_real_bdd_label(self):
        for src, dst in an.MONO3D_TO_BDD.items():
            self.assertIn(src, an.MONO3D_NAMES, "%r is not a model class" % src)
            self.assertIn(dst, an.BDD_DET, "%r is not a BDD label" % dst)

    def test_unmapped_mono3d_classes_are_the_nuscenes_only_ones(self):
        unmapped = set(an.MONO3D_NAMES) - set(an.MONO3D_TO_BDD)
        self.assertEqual(unmapped, {"trailer", "construction_vehicle",
                                    "traffic_cone", "barrier"})

    def test_coco_to_bdd_targets_exist(self):
        for dst in an.COCO_TO_BDD.values():
            self.assertIn(dst, an.BDD_DET)

    def test_to_bdd_name_renames_only_what_it_should(self):
        self.assertEqual(an.to_bdd_name("person"), "pedestrian")
        self.assertEqual(an.to_bdd_name("car"), "car")


class Registry(unittest.TestCase):
    REQUIRED = ("label", "shape", "taxonomy", "default_model", "alternatives",
                "why", "status", "caveat", "track")

    def test_every_task_is_complete(self):
        reg = an.load_registry()
        self.assertTrue(reg)
        for name, spec in reg.items():
            for key in self.REQUIRED:
                self.assertIn(key, spec, "task %r is missing %r" % (name, key))

    def test_every_task_has_an_adapter(self):
        for name in an.load_registry():
            self.assertIn(name, an.ADAPTERS, "task %r has no adapter" % name)

    def test_every_adapter_has_a_task(self):
        reg = an.load_registry()
        for name in an.ADAPTERS:
            self.assertIn(name, reg, "adapter %r is not in the registry" % name)

    def test_declared_shapes_are_ones_cvat_accepts(self):
        valid = {"rectangle", "polygon", "polyline", "points", "ellipse",
                 "cuboid", "mask", "skeleton"}
        for name, spec in an.load_registry().items():
            self.assertIn(spec["shape"], valid,
                          "task %r declares shape %r" % (name, spec["shape"]))


class CleanupHint(unittest.TestCase):
    """Every check run leaves a task behind, and now it says so.

    The deliberate non-feature here is as important as the feature: there is
    no flag that deletes a task. Deleting one removes its data and its
    annotations, and a tool that puts that a keystroke away is a decision its
    owner should approve before it exists. The accumulation problem was that
    nobody was told; that part is fixed.
    """

    def test_the_hint_names_the_task_that_was_created(self):
        lines = ck.cleanup_hint("http://localhost:8080", 42)
        self.assertTrue(any("42" in l for l in lines))

    def test_the_hint_points_at_the_right_server(self):
        lines = ck.cleanup_hint("http://localhost:8080/", 42)
        joined = " ".join(lines)
        self.assertIn("http://localhost:8080/tasks", joined)
        self.assertNotIn("//tasks", joined)      # the trailing slash is handled

    def test_the_hint_says_how_to_remove_it(self):
        joined = " ".join(ck.cleanup_hint("http://localhost:8080", 1)).lower()
        self.assertIn("delete", joined)

    def test_cvatkit_has_no_way_to_delete_a_task(self):
        # Structural, and the point of the whole tick. clear_auto_shapes
        # removes SHAPES from a job, which is reversible by re-running the
        # adapter. Removing a task is not. If someone adds an HTTP DELETE
        # here later, this fails and makes them justify it.
        import ast
        import os
        src = open(os.path.join(os.path.dirname(os.path.abspath(ck.__file__)),
                                "cvatkit.py"), encoding="utf-8").read()
        tree = ast.parse(src)
        for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
            body = ast.get_source_segment(src, fn) or ""
            self.assertNotIn('method="DELETE"', body,
                             "%s issues an HTTP DELETE" % fn.name)
            self.assertNotIn("requests.delete", body,
                             "%s issues an HTTP DELETE" % fn.name)


class Dependencies(unittest.TestCase):
    """requirements.txt must cover everything the code actually imports.

    Written after an AST scan found ELEVEN third-party imports where the
    backlog note had listed six: PIL, huggingface_hub, torch and transformers
    had all been forgotten. Recalling a dependency list does not work, so this
    derives it from the source every run.
    """

    @classmethod
    def setUpClass(cls):
        import ast
        import os
        import sys
        cls.here = os.path.dirname(os.path.abspath(an.__file__))
        with open(os.path.join(cls.here, "requirements.txt"),
                  encoding="utf-8") as fh:
            cls.req = fh.read()
        # The camera review is an add-on with its own file; its imports are
        # recorded there, not in the core list (2026-11-25).
        with open(os.path.join(cls.here, "requirements-review.txt"),
                  encoding="utf-8") as fh:
            cls.addon = fh.read()
        cls.req = cls.req + chr(10) + cls.addon
        local = {"annotate", "cvatkit", "localcheck", "localcheck3d",
                 "pcd3d", "test_geometry", "demo", "guide", "framecheck",
                 "roadscene", "demo_day11", "demo_day11_ui", "regress", "demo_push",
                 "lidar3d", "track3d", "pointpillars", "camreview", "bevfusion3d", "pipeline3d"}
        cls.third_party = set()
        for name in ("annotate.py", "cvatkit.py", "localcheck.py",
                     "localcheck3d.py", "pcd3d.py", "test_geometry.py", "guide.py",
                     "framecheck.py", "roadscene.py", "demo_day11.py",
                     "demo_day11_ui.py", "lidar3d.py", "track3d.py", "pointpillars.py", "camreview.py",
                     "bevfusion3d.py", "pipeline3d.py"):
            path = os.path.join(cls.here, name)
            with open(path, encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), name)
            # walk, not tree.body: several imports sit inside functions, which
            # is exactly where a forgotten dependency hides.
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import):
                    mods = [al.name.split(".")[0] for al in n.names]
                elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                    mods = [n.module.split(".")[0]]
                for m in mods:
                    if m not in sys.stdlib_module_names and m not in local:
                        cls.third_party.add(m)

    def test_the_scan_finds_the_dependencies_we_know_about(self):
        # A canary: if this set shrinks, the scan broke rather than the code
        # getting simpler, and every other test here would pass vacuously.
        for known in ("numpy", "cv2", "torch", "mediapipe", "onnxruntime",
                      "ultralytics", "requests", "PIL", "ai_edge_litert"):
            self.assertIn(known, self.third_party,
                          "the import scan stopped finding %s" % known)

    def test_every_third_party_import_is_recorded(self):
        for mod in sorted(self.third_party):
            self.assertIn(mod, self.req,
                          "%s is imported but not in requirements.txt" % mod)

    def test_every_requirement_names_its_import(self):
        # The package name and the import name differ often enough that the
        # file is useless without the mapping: pillow/PIL, opencv-python/cv2,
        # ai-edge-litert/ai_edge_litert.
        for line in self.req.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            self.assertIn("# import ", line,
                          "requirement %r does not say what it is imported as"
                          % line)

    def test_requirements_are_floors_not_exact_pins(self):
        for line in self.req.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            pkg = line.split("#")[0].strip()
            self.assertNotIn("==", pkg,
                             "%r is pinned exactly; floors install more "
                             "reliably on other machines" % pkg)
            self.assertIn(">=", pkg, "%r has no version floor" % pkg)


class DryRun(unittest.TestCase):
    """A dry run must not be able to write. That is the whole contract.

    write_plan() is the one place that decides what counts as a server-side
    change, so the rule is tested here rather than inferred from reading
    main().
    """

    def args(self, **kw):
        import types
        base = dict(job=None, images=None, push=False, clear=False,
                    stats=False, dry_run=False, model=None, classes=None,
                    ensemble=None)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def test_an_offline_run_plans_no_writes(self):
        self.assertEqual(an.write_plan(self.args(images="x", stats=True)), [])

    def test_push_against_a_job_is_a_write(self):
        plan = an.write_plan(self.args(job=7, push=True), 12)
        self.assertEqual(len(plan), 1)
        self.assertIn("job 7", plan[0])
        self.assertIn("12", plan[0])

    def test_clear_against_a_job_is_a_write(self):
        plan = an.write_plan(self.args(job=7, clear=True))
        self.assertEqual(len(plan), 1)
        self.assertIn("delete", plan[0])

    def test_clear_and_push_are_two_separate_writes_in_order(self):
        plan = an.write_plan(self.args(job=7, clear=True, push=True), 3)
        self.assertEqual(len(plan), 2)
        self.assertIn("delete", plan[0])     # the destructive one is named first
        self.assertIn("add", plan[1])

    def test_push_without_a_job_writes_nothing(self):
        # --push needs --job; without one there is no server to write to.
        self.assertEqual(an.write_plan(self.args(images="x", push=True)), [])

    def test_dry_run_counts_as_an_action_so_the_cli_does_not_refuse_it(self):
        self.assertEqual(an.run_problems(self.args(images="x", dry_run=True)), [])
        self.assertEqual(an.run_problems(self.args(job=1, dry_run=True)), [])

    def test_the_old_actions_still_count(self):
        for flag in ("push", "clear", "stats"):
            self.assertEqual(
                an.run_problems(self.args(images="x", **{flag: True})), [])

    def test_a_run_with_no_action_at_all_is_still_refused(self):
        problems = an.run_problems(self.args(images="x"))
        self.assertEqual(len(problems), 1)
        self.assertIn("--dry-run", problems[0])

    def test_main_never_writes_under_dry_run(self):
        # Read main() and check that both server-changing calls sit on a
        # branch guarded by dry_run. Reading the source is the point: a test
        # that called main() would need a live CVAT, and this rule must hold
        # without one.
        import ast
        import os
        src = open(os.path.join(os.path.dirname(os.path.abspath(an.__file__)),
                                "annotate.py"), encoding="utf-8").read()
        tree = ast.parse(src)
        main = [n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "main"][0]
        for call in ("push_shapes", "clear_auto_shapes"):
            guarded = False
            for node in ast.walk(main):
                if not isinstance(node, ast.If):
                    continue
                test_src = ast.get_source_segment(src, node.test) or ""
                if "dry_run" not in test_src:
                    continue
                # the call must appear in a branch of an if that mentions dry_run
                whole = ast.get_source_segment(src, node) or ""
                if call in whole:
                    guarded = True
            self.assertTrue(guarded,
                            "%s is not guarded by a dry_run branch in main()"
                            % call)


class ExceptionHandling(unittest.TestCase):
    """Two broad handlers, treated oppositely on purpose.

    http_detail runs while another failure is already being reported, so it
    must never raise and stays broad. job_dimension returns None on failure
    and the caller downgrades that to a warning, so catching everything there
    would hide a bug in this code behind "could not read the dimension".
    """

    def test_http_detail_never_raises_whatever_it_is_given(self):
        class NoRead:
            code, reason = 500, "x"

        class ReadBlowsUp:
            code, reason = 500, "x"

            def read(self):
                raise RuntimeError("something unexpected")

        class ReadReturnsNonsense:
            code, reason = 500, "x"

            def read(self):
                return 12345          # not bytes

        class NoAttributesAtAll:
            pass

        for obj in (NoRead(), ReadBlowsUp(), ReadReturnsNonsense(),
                    NoAttributesAtAll(), None, "a string", 7):
            try:
                out = ck.http_detail(obj)
            except Exception as e:                       # noqa: BLE001
                self.fail("http_detail raised %s on %r" % (type(e).__name__, obj))
            self.assertIsInstance(out, str)

    def test_job_dimension_returns_none_for_the_failures_it_should_absorb(self):
        import json
        import urllib.error
        real = ck.get
        for err in (urllib.error.URLError("down"),
                    urllib.error.HTTPError("u", 404, "nf", {}, None),
                    OSError("socket"),
                    TimeoutError("slow"),
                    json.JSONDecodeError("bad", "{", 0),
                    KeyError("task_id"),
                    TypeError("shape changed")):
            def boom(*a, **k):
                raise err
            ck.get = boom
            try:
                self.assertIsNone(
                    ck.job_dimension("http://localhost:8080", "t", 1),
                    "%s should have been absorbed" % type(err).__name__)
            finally:
                ck.get = real

    def test_job_dimension_does_not_hide_a_bug_in_this_code(self):
        # The whole reason for narrowing. A NameError here used to return
        # None, the caller turned that into a warning, and the run carried on
        # against a job whose dimension had never actually been checked.
        real = ck.get
        for err in (NameError("typo"), ImportError("missing"),
                    ZeroDivisionError("oops")):
            def boom(*a, **k):
                raise err
            ck.get = boom
            try:
                with self.assertRaises(type(err),
                                       msg="%s was swallowed" % type(err).__name__):
                    ck.job_dimension("http://localhost:8080", "t", 1)
            finally:
                ck.get = real


class IgnoreBottom(unittest.TestCase):
    """--ignore-bottom is honoured by two tasks and ignored by six.

    It used to be ignored SILENTLY, which is the worst of the three options:
    the caller believes the dashboard was excluded and it was not. The two
    that honour it behave differently on purpose, because a mask can be cut
    off at the line and a rigid cuboid can only be kept or dropped whole.
    """

    def test_no_warning_when_the_flag_is_not_used(self):
        for task in ("seg", "bbox", "pose"):
            self.assertIsNone(an.ignore_bottom_warning(task, 0.0))

    def test_no_warning_for_a_task_that_honours_it(self):
        for task in an.IGNORE_BOTTOM:
            self.assertIsNone(an.ignore_bottom_warning(task, 0.12))

    def test_warns_for_every_task_that_would_ignore_it(self):
        for task in set(an.ADAPTERS) - set(an.IGNORE_BOTTOM):
            msg = an.ignore_bottom_warning(task, 0.12)
            self.assertIsNotNone(msg, "%s accepts the flag silently" % task)
            self.assertIn(task, msg)

    def test_the_warning_says_which_tasks_do_honour_it(self):
        msg = an.ignore_bottom_warning("bbox", 0.12)
        for task in an.IGNORE_BOTTOM:
            self.assertIn(task, msg)

    def test_the_map_matches_the_adapters_that_actually_use_it(self):
        # Anti-drift: if someone teaches another adapter to honour the flag
        # and forgets the map, the warning would lie. Read the source rather
        # than trusting the map to have been kept up to date.
        import ast
        import os
        src = open(os.path.join(os.path.dirname(os.path.abspath(an.__file__)),
                                "annotate.py"), encoding="utf-8").read()
        tree = ast.parse(src)
        uses = set()
        for fn in [n for n in tree.body
                   if isinstance(n, ast.FunctionDef)
                   and n.name.startswith("adapter_")]:
            body = ast.get_source_segment(src, fn) or ""
            if "ignore_bottom" in body:
                uses.add(fn.name[len("adapter_"):])
        # adapter_cuboid serves the task named cuboid3d.
        declared = {"cuboid" if t == "cuboid3d" else t for t in an.IGNORE_BOTTOM}
        self.assertEqual(
            uses, declared,
            "IGNORE_BOTTOM says %s but the adapters using the flag are %s"
            % (sorted(declared), sorted(uses)))


class CliContract(unittest.TestCase):
    """Which flag combinations are refused, and how options resolve.

    This was 14 lines inside a 145-line main() and so had never been tested
    at all. The imperative rest of main() still is not, which is the point of
    pulling only the decidable part out.
    """

    def args(self, **kw):
        import types
        base = dict(job=None, images=None, push=False, clear=False,
                    stats=False, dry_run=False, model=None, classes=None,
                    ensemble=None)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def test_a_run_with_no_source_and_no_action_reports_both(self):
        self.assertEqual(len(an.run_problems(self.args())), 2)

    def test_a_source_without_an_action_does_nothing(self):
        problems = an.run_problems(self.args(images="x"))
        self.assertEqual(len(problems), 1)
        self.assertIn("nothing would happen", problems[0])

    def test_an_action_without_a_source_has_nowhere_to_read(self):
        problems = an.run_problems(self.args(push=True))
        self.assertEqual(len(problems), 1)
        self.assertIn("--job or --images", problems[0])

    def test_any_one_action_flag_is_enough(self):
        for flag in ("push", "clear", "stats"):
            self.assertEqual(an.run_problems(self.args(images="x", **{flag: True})), [])

    def test_either_source_is_enough(self):
        self.assertEqual(an.run_problems(self.args(job=1, stats=True)), [])
        self.assertEqual(an.run_problems(self.args(images="x", stats=True)), [])

    def test_a_ready_task_is_not_refused(self):
        spec = {"status": "working", "why": "", "default_model": "m"}
        self.assertIsNone(an.unbuilt_refusal(spec, "seg", None))

    def test_an_unbuilt_task_is_refused_and_says_why(self):
        spec = {"status": "unbuilt", "why": "no checkpoint found",
                "alternatives": ["a", "b"], "default_model": None}
        msg = an.unbuilt_refusal(spec, "cuboid3d", None)
        self.assertIsNotNone(msg)
        self.assertIn("cuboid3d", msg)
        self.assertIn("no checkpoint found", msg)
        self.assertIn("a, b", msg)

    def test_an_explicit_model_overrides_the_refusal(self):
        # The override is the whole point: it says the caller knows the
        # registry has nothing and wants to try something regardless.
        spec = {"status": "unbuilt", "why": "x", "default_model": None}
        self.assertIsNone(an.unbuilt_refusal(spec, "t", "some/model.onnx"))

    def test_blocked_is_refused_the_same_as_unbuilt(self):
        spec = {"status": "blocked", "why": "x", "default_model": None}
        self.assertIsNotNone(an.unbuilt_refusal(spec, "t", None))

    def test_the_model_falls_back_to_the_registry(self):
        a = an.resolve_options(self.args(), {"default_model": "from/registry"})
        self.assertEqual(a.model, "from/registry")

    def test_an_explicit_model_wins(self):
        a = an.resolve_options(self.args(model="mine"), {"default_model": "theirs"})
        self.assertEqual(a.model, "mine")

    def test_classes_parse_to_a_set_with_whitespace_stripped(self):
        a = an.resolve_options(self.args(classes=" car , bus "), {"default_model": None})
        self.assertEqual(a.wanted, {"car", "bus"})

    def test_no_classes_means_no_filter_rather_than_an_empty_one(self):
        # An empty set would filter everything out; None means "keep all".
        a = an.resolve_options(self.args(), {"default_model": None})
        self.assertIsNone(a.wanted)

    def test_the_ensemble_list_drops_empty_entries(self):
        a = an.resolve_options(self.args(ensemble="x.pt, ,y.pt,"),
                               {"default_model": None})
        self.assertEqual(a.ensemble, ["x.pt", "y.pt"])

    def test_no_ensemble_is_an_empty_list(self):
        a = an.resolve_options(self.args(), {"default_model": None})
        self.assertEqual(a.ensemble, [])


class ReadmeMatchesReality(unittest.TestCase):
    """Stop the README drifting away from the code again.

    It had gone stale in a way nothing could catch: it called two working
    tasks "not built", said five of eight were exercised when all eight were,
    and repeated a claim about 3D that had already been disproved. Prose
    cannot be trusted to stay true on its own, so the checkable parts of it
    are checked here.
    """

    @classmethod
    def setUpClass(cls):
        import os
        here = os.path.dirname(os.path.abspath(an.__file__))
        cls.here = here
        with open(os.path.join(here, "README.md"), encoding="utf-8") as fh:
            cls.text = fh.read()
        cls.reg = an.load_registry()

    def test_every_task_is_documented(self):
        for name in self.reg:
            self.assertIn("`%s`" % name, self.text,
                          "task %r is in the registry but not in the README"
                          % name)

    def test_no_working_task_is_called_unbuilt(self):
        # The exact drift that happened: lane and cuboid3d both worked while
        # the README still listed them as not built.
        #
        # Matched per LINE, anchored at the start of the row, rather than as a
        # substring of the whole file. The loose version read the coverage
        # table's row "| `tracks[]` | `tracking` | - |" as the claim
        # "| `tracking` | - |" and failed a README that was correct: a
        # three-column row happens to contain a two-column one.
        rows = [l.strip() for l in self.text.splitlines()]
        for name, spec in self.reg.items():
            if not spec["status"].startswith("working"):
                continue
            for claim in ("| `%s` | — |" % name, "| `%s` | - |" % name):
                for row in rows:
                    self.assertFalse(
                        row.startswith(claim),
                        "README shows working task %r with no model" % name)

    def test_every_file_the_readme_lists_exists(self):
        import os
        import re
        for fname in re.findall(r"`([a-z0-9_]+\.py)`", self.text):
            self.assertTrue(os.path.isfile(os.path.join(self.here, fname)),
                            "README names %s, which does not exist" % fname)

    def test_the_quoted_regression_covers_every_task(self):
        # The README quotes one canonical line of expected counts. If a task
        # is added and that line is not updated, the line is now misleading.
        import re
        m = re.search(r"`(seg \d+ \|[^`]*)`", self.text)
        self.assertIsNotNone(m, "README no longer quotes the regression line")
        quoted = {p.strip().rsplit(" ", 1)[0].strip()
                  for p in m.group(1).split("|")}
        self.assertEqual(quoted, set(self.reg),
                         "the regression line in the README and the registry "
                         "name different tasks")

    def test_the_quoted_regression_carries_the_numbers_the_script_expects(self):
        # 2026-11-22: bbox went from 40 to 52 with its default detector. The
        # test above only compared the task names, so the README could have
        # gone on quoting 40 for as long as nobody read it.
        import re
        import regress
        m = re.search(r"`(seg \d+ \|[^`]*)`", self.text)
        quoted = {}
        for part in m.group(1).split("|"):
            name, n = part.strip().rsplit(" ", 1)
            quoted[name.strip()] = int(n)
        self.assertEqual(quoted, {task: case[2] for task, case in regress.CASES.items()})

    def test_both_cuboid_layouts_are_explained(self):
        # The single most expensive thing to rediscover: one shape type, two
        # incompatible 16-float layouts, and the server accepts either.
        self.assertIn("cvatkit.cuboid_3d", self.text)
        for fragment in ("x0,y0", "rx,ry,rz"):
            self.assertIn(fragment, self.text,
                          "README stopped showing the %s layout" % fragment)


class DimensionGuard(unittest.TestCase):
    """A 3D point-cloud job must refuse every adapter, not just the cuboid one.

    The hazard is uniform: CVAT accepts 2D image coordinates on a 3D job
    without complaint and reads them as metres. The guard originally covered
    only the cuboid task, which left the identical hole open for the other
    seven.
    """

    SHAPES = ("polygon", "rectangle", "polyline", "points", "cuboid")

    def test_a_2d_job_accepts_everything(self):
        for shape in self.SHAPES:
            self.assertIsNone(ck.dimension_verdict("2d", "t", shape))

    def test_a_3d_job_refuses_everything(self):
        for shape in self.SHAPES:
            self.assertIsNotNone(ck.dimension_verdict("3d", "t", shape),
                                 "%s was allowed on a 3D job" % shape)

    def test_a_3d_job_refuses_the_cuboid_task_too(self):
        # The nearest miss: the right shape type, the wrong one of its two
        # 16-float layouts.
        why = ck.dimension_verdict("3d", "cuboid3d", "cuboid")
        self.assertIsNotNone(why)
        self.assertIn("cuboid3d", why)

    def test_the_reason_names_the_task_and_what_it_emits(self):
        why = ck.dimension_verdict("3d", "seg", "polygon")
        self.assertIn("seg", why)
        self.assertIn("polygon", why)

    def test_an_unknown_dimension_does_not_block(self):
        # Unknown is handled by warning at the call site, not by refusing:
        # failing shut here would make the tool unusable whenever the extra
        # lookup fails for an unrelated reason.
        for shape in self.SHAPES:
            self.assertIsNone(ck.dimension_verdict(None, "t", shape))


class ShapeValidation(unittest.TestCase):
    """Catch a malformed payload here rather than as an HTTP 400.

    CVAT answers a bad payload by naming a field, not by naming which of
    several hundred shapes was wrong, so these checks run before the request.
    """

    def ok(self, stype, npoints):
        return {"type": stype, "label_id": 1, "frame": 0,
                "points": [0.0] * npoints}

    def test_accepts_one_good_shape_of_every_type_the_adapters_emit(self):
        for stype, n in (("rectangle", 4), ("polygon", 6), ("polyline", 4),
                         ("points", 2), ("cuboid", 16), ("ellipse", 4)):
            ck.validate_shapes([self.ok(stype, n)])

    def test_rejects_a_missing_field(self):
        for key in ("type", "label_id", "frame", "points"):
            s = self.ok("rectangle", 4)
            del s[key]
            with self.assertRaises(ValueError) as c:
                ck.validate_shapes([s])
            self.assertIn(key, str(c.exception))

    def test_rejects_a_shape_type_cvat_does_not_have(self):
        with self.assertRaises(ValueError) as c:
            ck.validate_shapes([self.ok("blob", 4)])
        self.assertIn("blob", str(c.exception))

    def test_rejects_the_wrong_exact_coordinate_count(self):
        # A cuboid with 15 is the mistake that would follow from confusing the
        # two 16-float layouts and dropping one of the reserved zeros.
        for stype, bad in (("rectangle", 3), ("rectangle", 5), ("cuboid", 15),
                           ("cuboid", 17), ("ellipse", 2)):
            with self.assertRaises(ValueError,
                                   msg="%s with %d was accepted" % (stype, bad)):
                ck.validate_shapes([self.ok(stype, bad)])

    def test_rejects_an_odd_number_of_coordinates(self):
        for stype in ("polygon", "polyline", "points"):
            with self.assertRaises(ValueError):
                ck.validate_shapes([self.ok(stype, 7)])

    def test_rejects_too_few_vertices(self):
        with self.assertRaises(ValueError):
            ck.validate_shapes([self.ok("polygon", 4)])    # two vertices
        with self.assertRaises(ValueError):
            ck.validate_shapes([self.ok("polyline", 2)])   # one vertex
        with self.assertRaises(ValueError):
            ck.validate_shapes([self.ok("points", 0)])     # none at all

    def test_rejects_a_frame_that_is_not_a_frame_index(self):
        for bad in (-1, 1.5, "0", None):
            s = self.ok("rectangle", 4)
            s["frame"] = bad
            with self.assertRaises(ValueError):
                ck.validate_shapes([s])

    def test_the_message_names_which_shape_is_wrong(self):
        shapes = [self.ok("rectangle", 4), self.ok("rectangle", 4),
                  self.ok("rectangle", 3)]
        with self.assertRaises(ValueError) as c:
            ck.validate_shapes(shapes)
        self.assertIn("shape 2", str(c.exception))

    def test_push_refuses_before_sending_anything(self):
        # The host is unroutable on purpose: reaching it would mean the
        # validation did not run first.
        with self.assertRaises(SystemExit) as c:
            ck.push_shapes("http://127.0.0.1:9", "tok", 1,
                           [self.ok("cuboid", 15)])
        self.assertIn("Nothing was sent", str(c.exception))

    def test_pushing_nothing_is_a_no_op(self):
        self.assertEqual(ck.push_shapes("http://127.0.0.1:9", "tok", 1, []), 0)


class TaskHelpers(unittest.TestCase):
    """The pure half of task creation.

    The POST itself belongs to the server and cannot be exercised offline, so
    the extraction deliberately put everything decidable into build_labels and
    left the request a single unchanged call.
    """

    def test_one_label_per_name_with_the_asked_for_type(self):
        got = ck.build_labels(["car", "bus"], "cuboid")
        self.assertEqual(len(got), 2)
        for lab in got:
            self.assertEqual(lab["type"], "cuboid")
            self.assertEqual(lab["attributes"], [])

    def test_labels_come_out_sorted(self):
        # Sorted so the colour a name gets does not depend on the order the
        # caller happened to collect its classes in.
        got = ck.build_labels(["truck", "bus", "car"], "rectangle")
        self.assertEqual([lab["name"] for lab in got], ["bus", "car", "truck"])

    def test_colours_are_valid_hex_and_distinct(self):
        got = ck.build_labels(["a", "b", "c", "d", "e"], "points")
        colours = [lab["color"] for lab in got]
        self.assertEqual(len(set(colours)), len(colours))
        for c in colours:
            self.assertRegex(c, r"^#[0-9a-f]{6}$")

    def test_a_task_with_no_labels_is_refused(self):
        with self.assertRaises(ValueError):
            ck.create_task("http://localhost:8080", "tok", "n", [], "cuboid")

    def test_http_detail_keeps_the_servers_explanation(self):
        import io
        import urllib.error
        err = urllib.error.HTTPError(
            "http://localhost:8080/api/tasks", 400, "Bad Request", {},
            io.BytesIO(b'{"labels": ["this field is required"]}'))
        detail = ck.http_detail(err)
        self.assertIn("400", detail)
        self.assertIn("this field is required", detail)

    def test_http_detail_truncates_a_huge_body(self):
        import io
        import urllib.error
        err = urllib.error.HTTPError("http://x", 500, "Server Error", {},
                                     io.BytesIO(b"x" * 5000))
        self.assertLess(len(ck.http_detail(err)), 700)

    def test_http_detail_survives_an_unreadable_body(self):
        class Broken:
            code = 503
            reason = "Service Unavailable"

            def read(self):
                raise OSError("socket gone")
        self.assertIn("503", ck.http_detail(Broken()))


class DataPolicy(unittest.TestCase):
    def test_local_hosts_are_recognised(self):
        for h in ("http://localhost:8080", "http://127.0.0.1:8080",
                  "http://app.localhost:3000"):
            self.assertTrue(ck.is_local_host(h), h)

    def test_remote_hosts_are_not(self):
        for h in ("https://cvat.edufun.ai", "https://app.cvat.ai",
                  "https://localhost.example.com"):
            self.assertFalse(ck.is_local_host(h), h)

    def test_caching_remote_data_is_refused(self):
        with self.assertRaises(SystemExit):
            ck.enforce_data_policy("https://cvat.edufun.ai", "somedir", None,
                                   False)

    def test_caching_local_data_is_allowed(self):
        ck.enforce_data_policy("http://localhost:8080", "somedir", None, False)

    def test_the_opt_out_has_to_be_asked_for(self):
        ck.enforce_data_policy("https://cvat.edufun.ai", "somedir", None, True)


class Corroboration(unittest.TestCase):
    """B1: a second model vouching for segmenter regions, and what it sets.

    Measured on fixtures/segtest before any of this was written: the detector
    vouched for 0 of 7 hallucinated persons and 7 of 12 real ones. These tests
    pin the geometry and the decision so that result cannot drift silently.
    """

    def test_csv_list_parses_and_empties(self):
        self.assertEqual(an.csv_list("person, rider"), ["person", "rider"])
        self.assertEqual(an.csv_list(""), [])
        self.assertEqual(an.csv_list(" , "), [])

    # ---- geometry: containment of the SMALLER box, not IoU

    def test_a_region_inside_a_detector_box_is_fully_covered(self):
        # region pixels 10..19 inclusive is the continuous extent [10, 20)
        self.assertAlmostEqual(
            an.corroboration((10, 10, 19, 19), [[10, 10, 20, 20]]), 1.0)

    def test_a_small_detector_box_inside_a_big_region_also_counts(self):
        # The case IoU gets wrong: a tight person box inside a loose mask.
        # Containment of the smaller box is 1.0; IoU here would be 0.04.
        self.assertAlmostEqual(
            an.corroboration((0, 0, 99, 99), [[40, 40, 60, 60]]), 1.0)

    def test_half_overlap_is_half(self):
        # region [0,10)x[0,10) = 100 px; box [5,15)x[0,10) overlaps 50 px of it
        self.assertAlmostEqual(
            an.corroboration((0, 0, 9, 9), [[5, 0, 15, 10]]), 0.5)

    def test_disjoint_boxes_do_not_vouch(self):
        self.assertEqual(an.corroboration((0, 0, 9, 9), [[50, 50, 60, 60]]), 0.0)

    def test_a_degenerate_detector_box_is_ignored(self):
        self.assertEqual(an.corroboration((0, 0, 9, 9), [[2, 2, 2, 8]]), 0.0)

    def test_the_best_box_wins(self):
        self.assertAlmostEqual(
            an.corroboration((0, 0, 9, 9),
                             [[5, 0, 15, 10], [0, 0, 10, 10]]), 1.0)

    # ---- the decision

    def _dets(self, cls, box):
        return {cls: [box]}

    def test_an_unchecked_class_is_left_alone(self):
        self.assertEqual(
            an.region_verdict("road", (0, 0, 9, 9), {}, {"person"}, set()),
            ("unchecked", None))

    def test_a_vouched_region_is_confirmed(self):
        self.assertEqual(
            an.region_verdict("person", (0, 0, 9, 19),
                              self._dets("pedestrian", [0, 0, 10, 20]),
                              {"person"}, set()),
            ("confirmed", an.SCORE_CONFIRMED))

    def test_an_unvouched_region_is_flagged_not_deleted_by_default(self):
        # The measured reason: 5 of 12 real people were unvouched too.
        self.assertEqual(
            an.region_verdict("person", (0, 0, 9, 19), {}, {"person"}, set()),
            ("review", an.SCORE_REVIEW))

    def test_strict_drops_only_the_unvouched(self):
        self.assertEqual(
            an.region_verdict("person", (0, 0, 9, 19), {}, set(), {"person"}),
            ("drop", None))
        self.assertEqual(
            an.region_verdict("person", (0, 0, 9, 19),
                              self._dets("person", [0, 0, 10, 20]),
                              set(), {"person"}),
            ("confirmed", an.SCORE_CONFIRMED))

    def test_a_box_of_the_wrong_class_does_not_vouch(self):
        # A car box over a 'person' region is evidence of nothing.
        self.assertEqual(
            an.region_verdict("person", (0, 0, 9, 19),
                              self._dets("car", [0, 0, 10, 20]),
                              {"person"}, set()),
            ("review", an.SCORE_REVIEW))

    def test_an_empty_region_cannot_be_confirmed(self):
        self.assertEqual(
            an.region_verdict("person", None,
                              self._dets("person", [0, 0, 10, 20]),
                              {"person"}, set()),
            ("review", an.SCORE_REVIEW))

    def test_exactly_half_covered_counts_as_vouched(self):
        self.assertEqual(
            an.region_verdict("person", (0, 0, 9, 9),
                              self._dets("person", [5, 0, 15, 10]),
                              {"person"}, set())[0], "confirmed")

    def test_the_review_score_sits_under_the_documented_filter(self):
        # The README and the run's own output tell the annotator to filter
        # Score < 0.5. If SCORE_REVIEW crept to 0.5 or above, that filter
        # would silently return nothing.
        self.assertLess(an.SCORE_REVIEW, 0.5)
        self.assertGreaterEqual(an.SCORE_CONFIRMED, 0.5)

    # ---- what CVAT will accept

    def test_a_score_outside_cvats_range_is_refused(self):
        base = {"type": "rectangle", "label_id": 1, "frame": 0,
                "points": [0.0, 0.0, 1.0, 1.0]}
        for bad in (1.2, -0.1, "0.5", True):
            s = dict(base, score=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                ck.validate_shapes([s])
        for ok in (0.0, 0.4, 1.0, 1):
            ck.validate_shapes([dict(base, score=ok)])


class MissedPersons(unittest.TestCase):
    """B2: people the detector sees and the segmenter left out.

    Measured on fixtures/segtest: two such people, both real when looked at.
    The second segmenter outlines one (recovered) and not the other, who is
    reported for drawing by hand instead of being invented as a box.
    """

    def test_a_detector_person_over_nothing_is_an_orphan(self):
        union = np.zeros((100, 100), dtype=bool)
        got = an.find_orphans(union, [([10, 10, 30, 60], 0.75)], 0.25)
        self.assertEqual(got, [((10, 10, 30, 60), 0.75)])

    def test_a_detector_person_over_a_segmenter_person_is_not(self):
        union = np.zeros((100, 100), dtype=bool)
        union[10:60, 10:30] = True
        self.assertEqual(
            an.find_orphans(union, [([10, 10, 30, 60], 0.75)], 0.25), [])

    def test_a_weak_detection_cannot_add_a_person(self):
        # Adding needs more evidence than vouching: 0.20 is below 0.25.
        union = np.zeros((100, 100), dtype=bool)
        self.assertEqual(
            an.find_orphans(union, [([10, 10, 30, 60], 0.20)], 0.25), [])

    def test_exactly_ten_percent_covered_is_not_an_orphan(self):
        union = np.zeros((100, 100), dtype=bool)
        union[0:10, 0:10] = True                 # 100 of the box's 1000 px
        self.assertEqual(
            an.find_orphans(union, [([0, 0, 10, 100], 0.9)], 0.25), [])

    def test_a_box_off_the_edge_is_clipped_not_dropped(self):
        union = np.zeros((50, 50), dtype=bool)
        got = an.find_orphans(union, [([40, 40, 80, 90], 0.9)], 0.25)
        self.assertEqual(got, [((40, 40, 50, 50), 0.9)])

    def test_a_degenerate_box_is_ignored(self):
        union = np.zeros((50, 50), dtype=bool)
        self.assertEqual(
            an.find_orphans(union, [([10, 10, 10, 40], 0.9)], 0.25), [])

    # ---- real geometry or nothing

    def test_recovery_uses_the_second_models_pixels(self):
        # Box rows/cols 10..29 = 400 px. Judge rows 12..49 x cols 14..25: only
        # rows 12..29 fall inside the box, so 18 x 12 = 216 px, share 0.54.
        # (The first version of this test claimed 300 px inside the box and
        # got 100, share 0.25, so the function rightly returned None.)
        judge = np.zeros((100, 100), dtype=bool)
        judge[12:50, 14:26] = True
        m = an.recover_mask((10, 10, 30, 30), judge, 0.30)
        self.assertIsNotNone(m)
        self.assertEqual(int(m.sum()), 216)      # only the part inside the box
        self.assertTrue(m[20, 20])
        self.assertFalse(m[40, 20])              # in the judge, outside the box

    def test_recovery_never_leaks_outside_the_box(self):
        judge = np.ones((100, 100), dtype=bool)  # second model says person everywhere
        m = an.recover_mask((10, 10, 20, 30), judge, 0.30)
        self.assertEqual(int(m.sum()), 200)
        self.assertFalse(m[5, 5])
        self.assertFalse(m[50, 50])

    def test_too_little_evidence_returns_nothing_never_a_box(self):
        # The mid-road man: neither segmenter has him. A rectangle labelled
        # person would be invented geometry, so the answer is None.
        judge = np.zeros((100, 100), dtype=bool)
        judge[10:12, 10:12] = True               # 4 px of a 400 px box
        self.assertIsNone(an.recover_mask((10, 10, 30, 30), judge, 0.30))

    def test_the_recovered_shape_is_not_the_rectangle(self):
        judge = np.zeros((100, 100), dtype=bool)
        judge[10:30, 14:26] = True               # a figure narrower than the box
        m = an.recover_mask((10, 10, 30, 30), judge, 0.30)
        self.assertLess(int(m.sum()), 20 * 20)


class MaskRle(unittest.TestCase):
    """CVAT's mask encoding, pinned to what CVAT itself produces.

    The expected vectors below were CAPTURED FROM CVAT, by running the same
    masks through MaskConverter.dm_mask_to_cvat_rle inside the running
    container and copying the result. They are not what this code produced
    and then approved of: an encoder checked only against its own decoder
    proves the two agree, which is a different and much weaker claim.
    """

    # (height, width, predicate, exactly what CVAT returned)
    CVAT_VECTORS = [
        (5, 5, lambda i, j, h, w: (i + j) % 2 == 1,
         [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
          1, 1, 1, 0, 0, 4, 4]),
        (7, 4, lambda i, j, h, w: i < 3,
         [0, 12, 0, 0, 3, 2]),
        (6, 9, lambda i, j, h, w: (i * w + j) % 7 < 3,
         [0, 3, 4, 3, 4, 3, 4, 3, 4, 3, 4, 3, 4, 3, 4, 3, 2, 0, 0, 8, 5]),
        (3, 3, lambda i, j, h, w: True,
         [0, 9, 0, 0, 2, 2]),
        (8, 8, lambda i, j, h, w: (i - 3) ** 2 + (j - 4) ** 2 < 9,
         [0, 25, 2, 1, 6, 5]),
        (4, 11, lambda i, j, h, w: j % 3 == 0,
         [0, 1, 2, 1, 2, 1, 2, 2, 2, 1, 2, 1, 2, 2, 2, 1, 2, 1, 2, 2, 2, 1,
          2, 1, 2, 1, 0, 0, 9, 3]),
    ]

    @staticmethod
    def _build(h, w, pred):
        a = np.zeros((h, w), dtype=bool)
        for i in range(h):
            for j in range(w):
                a[i, j] = bool(pred(i, j, h, w))
        return a

    def test_the_encoder_matches_cvats_own_output(self):
        for h, w, pred, expected in self.CVAT_VECTORS:
            got = [int(v) for v in
                   ck.mask_shape(1, 0, self._build(h, w, pred))["points"]]
            self.assertEqual(got, expected, "%dx%d" % (h, w))

    def test_a_leading_zero_run_is_written_when_the_first_pixel_is_set(self):
        # CVAT reads runs as alternating off/on starting at OFF, so a mask
        # whose first pixel is set needs an empty first run. Dropping it
        # inverts the whole mask, and nothing would reject that.
        a = np.ones((2, 3), dtype=bool)
        self.assertEqual([int(v) for v in ck.mask_shape(1, 0, a)["points"]],
                         [0, 6, 0, 0, 2, 1])
        # IT IS THE CROP'S FIRST PIXEL THAT DECIDES, not the image's. An
        # earlier version of this test put set pixels away from the origin
        # and expected a real leading run, forgetting that cropping moves
        # the origin onto them. An L shape is the honest case: its top-left
        # corner is genuinely empty after cropping.
        b = np.zeros((4, 4), dtype=bool)
        b[1, 2] = True
        b[2, 1] = True
        b[2, 2] = True
        pts = [int(v) for v in ck.mask_shape(1, 0, b)["points"]]
        self.assertEqual(pts[-4:], [1, 1, 2, 2])
        self.assertEqual(pts[:-4], [1, 3])

    def test_runs_always_sum_to_the_box_area(self):
        for h, w, pred, _ in self.CVAT_VECTORS:
            pts = ck.mask_shape(1, 0, self._build(h, w, pred))["points"]
            l, t, r, b = (int(v) for v in pts[-4:])
            self.assertEqual(sum(int(v) for v in pts[:-4]),
                             (r - l + 1) * (b - t + 1), "%dx%d" % (h, w))

    def test_encode_decode_round_trips_pixel_for_pixel(self):
        rng = np.random.default_rng(11)
        for trial in range(120):
            h, w = int(rng.integers(3, 30)), int(rng.integers(3, 30))
            a = rng.random((h, w)) < float(rng.uniform(0.08, 0.92))
            if not a.any():
                continue
            pts = ck.mask_shape(1, 0, a)["points"]
            tight, left, top = ck.rle_decode(pts)
            full = np.zeros_like(a)
            full[top:top + tight.shape[0], left:left + tight.shape[1]] = tight
            self.assertTrue(np.array_equal(full, a), "trial %d" % trial)

    def test_the_box_is_tight_and_inclusive(self):
        a = np.zeros((10, 12), dtype=bool)
        a[3:6, 4:9] = True          # rows 3..5, cols 4..8
        pts = ck.mask_shape(1, 0, a)["points"]
        self.assertEqual([int(v) for v in pts[-4:]], [4, 3, 8, 5])

    def test_an_empty_mask_is_refused(self):
        with self.assertRaises(ValueError):
            ck.mask_shape(1, 0, np.zeros((5, 5), dtype=bool))

    def test_bounds_that_disagree_with_the_runs_are_refused(self):
        # The failure CVAT does NOT catch: it draws the mask, shifted.
        a = np.zeros((6, 6), dtype=bool)
        a[1:4, 2:5] = True
        s = ck.mask_shape(1, 0, a)
        s["points"][-1] = s["points"][-1] + 1      # stretch the box by a row
        with self.assertRaises(ValueError) as caught:
            ck.validate_shapes([s])
        self.assertIn("wrong place", str(caught.exception))

    def test_inside_out_bounds_are_refused(self):
        with self.assertRaises(ValueError):
            ck.rle_decode([0, 4, 9, 9, 2, 2])

    def test_a_mask_too_short_to_hold_bounds_is_refused(self):
        with self.assertRaises(ValueError):
            ck.rle_decode([0, 1, 2])


class HarnessArguments(unittest.TestCase):
    """localcheck must define every argument an adapter reads.

    It builds its own parser rather than reusing annotate's, so a flag added
    for a new task is easy to add in one place and forget in the other. The
    failure is invisible until runtime, and specifically until AFTER the
    model has run, which on the pose fixtures is seven seconds of work
    thrown away and, on a live run, a prompt the user has already answered.
    Found exactly that way: --skeleton-label existed in annotate and not in
    localcheck, and the crash came after the detector finished.
    """

    @staticmethod
    def _adapter_arg_reads():
        import ast
        import os
        here = os.path.dirname(os.path.abspath(an.__file__))
        with open(os.path.join(here, "annotate.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), "annotate.py")
        wanted = set()
        for node in ast.walk(tree):
            if not (isinstance(node, ast.FunctionDef)
                    and node.name.startswith("adapter_")):
                continue
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Attribute)
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id == "a"):
                    wanted.add(sub.attr)
        return wanted

    @staticmethod
    def _localcheck_defines():
        import ast
        import os
        here = os.path.dirname(os.path.abspath(an.__file__))
        with open(os.path.join(here, "localcheck.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), "localcheck.py")
        have = set()
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and getattr(node.func, "attr", "") == "add_argument"):
                for arg in node.args:
                    if (isinstance(arg, ast.Constant)
                            and str(arg.value).startswith("--")):
                        have.add(str(arg.value)[2:].replace("-", "_"))
            # attributes the harness sets on the namespace by hand
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if (isinstance(t, ast.Attribute)
                            and isinstance(t.value, ast.Name)
                            and t.value.id == "a"):
                        have.add(t.attr)
            # A call to the CLI's own resolver sets whatever that resolver
            # sets. Read from its source, so the two cannot drift apart: when
            # localcheck switched to resolve_options, its hand-written
            # `a.wanted = ...` went away and this test, which could not see
            # the resolver, reported wanted as missing.
            if (isinstance(node, ast.Call)
                    and getattr(node.func, "attr", "") == "resolve_options"):
                have |= HarnessArguments._resolver_sets()
        return have

    @staticmethod
    def _resolver_sets():
        import ast
        import os
        here = os.path.dirname(os.path.abspath(an.__file__))
        with open(os.path.join(here, "annotate.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), "annotate.py")
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "resolve_options"][0]
        out = set()
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Assign):
                for t in sub.targets:
                    if (isinstance(t, ast.Attribute)
                            and isinstance(t.value, ast.Name)
                            and t.value.id == "a"):
                        out.add(t.attr)
        return out

    def test_the_resolver_scan_sees_what_resolve_options_sets(self):
        # Canary for the scan above: an empty set would let a missing
        # attribute through.
        self.assertTrue({"model", "wanted", "ensemble"} <= self._resolver_sets())

    def test_localcheck_defines_every_argument_an_adapter_reads(self):
        wanted = self._adapter_arg_reads()
        have = self._localcheck_defines()
        # joint_ids and lidar_scores are read with getattr and a default, so
        # their absence is the documented offline case rather than a missing
        # flag. lidar_scores is set only by a caller that wants the per-frame
        # detector scores (the web demo's local server), never on the command line.
        missing = sorted(wanted - have - {"joint_ids", "lidar_scores"})
        self.assertEqual(missing, [],
                         "localcheck has no --%s, so any task whose adapter "
                         "reads it crashes after the model has already run"
                         % ", --".join(missing))

    def test_the_scan_sees_the_arguments_we_know_about(self):
        # Without this, a broken scanner returning an empty set would make
        # the test above pass vacuously.
        wanted = self._adapter_arg_reads()
        for known in ("conf", "model", "skeleton_label", "kp_conf",
                      "min_joints", "tracker", "min_track_frames",
                      "track_gate", "hfov", "lane_label"):
            self.assertIn(known, wanted, known)


class TrackPayload(unittest.TestCase):
    """Tracks: the second array of CVAT's annotation payload.

    A track is not a shape, and the places the two schemas differ are exactly
    the places this went wrong on the first run.
    """

    @staticmethod
    def _box(frame, x=10.0):
        return ck.tracked_shape(frame, "rectangle", [x, 20.0, x + 30.0, 80.0])

    def test_a_tracked_shape_carries_no_label_of_its_own(self):
        # The label belongs to the track. CVAT's TrackedShapeSerializer has no
        # label field, and the first version of validate_tracks demanded one,
        # which rejected every valid track the adapter produced.
        s = self._box(0)
        self.assertNotIn("label_id", s)
        for key in ("type", "frame", "points", "occluded", "outside",
                    "z_order", "rotation", "attributes"):
            self.assertIn(key, s)

    def test_a_tracked_shape_has_no_keyframe_field(self):
        # The CVAT interface says "keyframe" everywhere; the API has no such
        # field and silently ignores one. Asserting its absence stops a
        # future edit adding a key that does nothing.
        self.assertNotIn("keyframe", self._box(0))

    def test_rotation_outside_cvats_range_is_refused(self):
        for bad in (-1.0, 360.1, 720.0):
            with self.assertRaises(ValueError):
                ck.tracked_shape(0, "rectangle", [0, 0, 1, 1], rotation=bad)
        ck.tracked_shape(0, "rectangle", [0, 0, 1, 1], rotation=360.0)
        ck.tracked_shape(0, "rectangle", [0, 0, 1, 1], rotation=0.0)

    def test_a_track_starts_on_its_first_frame_and_is_sorted(self):
        t = ck.track(7, [self._box(5), self._box(2), self._box(9)])
        self.assertEqual(t["frame"], 2)
        self.assertEqual([s["frame"] for s in t["shapes"]], [2, 5, 9])
        self.assertEqual(t["label_id"], 7)
        self.assertEqual(t["source"], "auto")
        self.assertEqual(t["elements"], [])

    def test_a_track_with_no_shapes_is_refused(self):
        with self.assertRaises(ValueError):
            ck.track(1, [])

    # ---- the terminator, which is the rule that matters most

    def test_close_track_marks_an_object_that_left_as_outside(self):
        shapes = ck.close_track([self._box(0), self._box(1)], 10)
        self.assertEqual(len(shapes), 3)
        self.assertEqual(shapes[-1]["frame"], 2)
        self.assertTrue(shapes[-1]["outside"])
        # The marker copies the last real box; CVAT needs a position on it.
        self.assertEqual(shapes[-1]["points"], shapes[-2]["points"])
        self.assertFalse(shapes[-2]["outside"])

    def test_close_track_leaves_an_object_still_present_at_the_end(self):
        # A marker at frame 10 of a 10-frame task is out of bounds, and the
        # object genuinely is visible on the last frame.
        shapes = ck.close_track([self._box(8), self._box(9)], 10)
        self.assertEqual(len(shapes), 2)
        self.assertFalse(shapes[-1]["outside"])

    def test_a_track_that_ends_early_without_a_marker_is_refused(self):
        # This is the failure that produces a job full of boxes around empty
        # road, and CVAT accepts it without complaint, so the check has to be
        # here or nowhere.
        t = ck.track(1, [self._box(0), self._box(1)])
        with self.assertRaises(ValueError) as caught:
            ck.validate_tracks([t], 10)
        self.assertIn("outside", str(caught.exception))
        # and with the marker it passes
        ck.validate_tracks([ck.track(1, ck.close_track(
            [self._box(0), self._box(1)], 10))], 10)

    def test_a_well_formed_track_passes(self):
        t = ck.track(1, ck.close_track([self._box(0), self._box(1)], 10))
        self.assertEqual(ck.validate_tracks([t], 10), 1)

    # ---- the rules CVAT will not warn about

    def test_two_shapes_on_one_frame_are_refused(self):
        t = ck.track(1, [self._box(3), self._box(3, x=99.0)])
        with self.assertRaises(ValueError) as caught:
            ck.validate_tracks([t], 10)
        self.assertIn("same frame", str(caught.exception))

    def test_a_track_mixing_shape_types_is_refused(self):
        t = ck.track(1, [self._box(0)])
        t["shapes"].append(ck.tracked_shape(1, "polygon",
                                            [0, 0, 1, 0, 1, 1]))
        with self.assertRaises(ValueError) as caught:
            ck.validate_tracks([t], None)
        self.assertIn("mixes shape types", str(caught.exception))

    def test_shapes_out_of_frame_order_are_refused(self):
        # track() sorts, so this can only arrive hand-built. It still has to
        # be caught, because CVAT's interpolation reads the list in order.
        t = ck.track(1, [self._box(0), self._box(4)])
        t["shapes"].reverse()
        t["frame"] = 4
        with self.assertRaises(ValueError) as caught:
            ck.validate_tracks([t], None)
        self.assertIn("frame order", str(caught.exception))

    def test_a_shape_past_the_end_of_the_task_is_refused(self):
        t = ck.track(1, [self._box(0), self._box(12)])
        with self.assertRaises(ValueError) as caught:
            ck.validate_tracks([t], 10)
        self.assertIn("only 10 frames", str(caught.exception))

    def test_a_track_whose_start_disagrees_with_its_shapes_is_refused(self):
        t = ck.track(1, ck.close_track([self._box(3), self._box(4)], 10))
        t["frame"] = 0
        with self.assertRaises(ValueError) as caught:
            ck.validate_tracks([t], 10)
        self.assertIn("starts on frame", str(caught.exception))

    def test_an_empty_track_is_refused(self):
        with self.assertRaises(ValueError):
            ck.validate_tracks([{"label_id": 1, "frame": 0, "shapes": []}], 10)

    # ---- the two validators must keep disagreeing about label_id

    def test_a_standalone_shape_still_needs_its_own_label(self):
        # The refactor that let tracked shapes omit label_id must not have
        # made it optional for ordinary shapes too.
        with self.assertRaises(ValueError) as caught:
            ck.validate_shapes([{"type": "rectangle", "frame": 0,
                                 "points": [0.0, 0.0, 1.0, 1.0]}])
        self.assertIn("label_id", str(caught.exception))

    def test_a_bad_point_count_inside_a_track_is_still_caught(self):
        t = ck.track(1, [ck.tracked_shape(0, "rectangle", [1.0, 2.0, 3.0])])
        with self.assertRaises(ValueError) as caught:
            ck.validate_tracks([t], None)
        self.assertIn("coordinates", str(caught.exception))

    # ---- what actually goes on the wire

    def test_push_tracks_puts_them_in_the_tracks_array(self):
        # The failure this guards against is a track posted into the shapes
        # array. CVAT accepts that and renders a pile of one-frame shapes
        # with no identity, which looks like a tracking failure rather than a
        # payload mistake. The request is captured, not sent.
        sent = {}

        def fake_patch(host, path, token, payload):
            sent["path"], sent["payload"] = path, payload

        saved = ck.patch
        ck.patch = fake_patch
        try:
            t = ck.track(1, ck.close_track([self._box(0), self._box(1)], 10))
            n = ck.push_tracks("http://localhost:8080", "tok", 42, [t], 10)
        finally:
            ck.patch = saved
        self.assertEqual(n, 1)
        self.assertEqual(sent["payload"]["shapes"], [])
        self.assertEqual(sent["payload"]["tags"], [])
        self.assertEqual(len(sent["payload"]["tracks"]), 1)
        self.assertIn("/api/jobs/42/annotations", sent["path"])

    def test_push_tracks_sends_nothing_at_all_when_validation_fails(self):
        # "Nothing was sent" has to be true, not just claimed in the message.
        calls = []
        saved = ck.patch
        ck.patch = lambda *args, **kw: calls.append(args)
        try:
            unterminated = ck.track(1, [self._box(0)])
            with self.assertRaises(SystemExit):
                ck.push_tracks("http://localhost:8080", "tok", 42,
                               [unterminated], 10)
        finally:
            ck.patch = saved
        self.assertEqual(calls, [])


class TrackGapAudit(unittest.TestCase):
    """Cutting a track where the object reappears somewhere impossible.

    The numbers here are the real ones from the Day 5 MOT lab, where this
    failure was found by hand after it had passed every check then written.
    """

    @staticmethod
    def _at(frame, cx, h=732.0, w=120.0):
        return ck.tracked_shape(frame, "rectangle",
                                [cx - w / 2, 100.0, cx + w / 2, 100.0 + h])

    def test_the_day5_teleport_is_cut(self):
        # A person left view at x=1268 on frame 117 and something appeared at
        # x=458 on frame 134. 810 px in 16 frames is not one person, and no
        # per-frame audit could see it: there are no per-frame steps inside a
        # gap to measure.
        shapes = [self._at(115, 1268.0), self._at(116, 1268.0),
                  self._at(117, 1268.0),
                  self._at(134, 458.0), self._at(135, 458.0)]
        runs = an.split_reappearances(shapes)
        self.assertEqual(len(runs), 2)
        self.assertEqual([s["frame"] for s in runs[0]], [115, 116, 117])
        self.assertEqual([s["frame"] for s in runs[1]], [134, 135])

    def test_a_short_hop_across_a_gap_is_bridged(self):
        # The other half: a real occlusion, where the object comes back about
        # where it went. Cutting this would throw away a correct identity.
        shapes = [self._at(40, 500.0), self._at(41, 505.0),
                  self._at(44, 520.0), self._at(45, 525.0)]
        self.assertEqual(len(an.split_reappearances(shapes)), 1)

    def test_the_gate_does_not_relax_as_the_gap_grows(self):
        # THE MEASURED BUG. The first version grew the gate with the miss
        # count, reached about 784 px and bridged the teleport above. The same
        # jump must be refused whether the object was missing for 3 frames or
        # 40, because a longer absence is weaker evidence, not stronger.
        for gap in (3, 16, 40):
            shapes = [self._at(10, 1268.0), self._at(10 + gap, 458.0)]
            self.assertEqual(
                len(an.split_reappearances(shapes)), 2,
                "an 810 px reappearance was bridged after a %d frame gap"
                % gap)

    def test_consecutive_frames_are_never_cut(self):
        # Documented limit: this audit only looks across gaps. A teleport
        # between adjacent frames is the tracker's own association to answer
        # for, and cutting here would fight it.
        shapes = [self._at(5, 100.0), self._at(6, 1500.0)]
        self.assertEqual(len(an.split_reappearances(shapes)), 1)

    def test_a_single_shape_survives_unchanged(self):
        shapes = [self._at(0, 100.0)]
        self.assertEqual(an.split_reappearances(shapes), [shapes])

    def test_frames_reach_the_tracker_in_order(self):
        # Tracking's one precondition that no other task has. Mutation
        # testing put this test here: deleting the sort inside the adapter
        # broke nothing, because the sort was not reachable from a test.
        jumbled = [{"index": 4, "name": "d"}, {"index": 0, "name": "a"},
                   {"index": 2, "name": "c"}, {"index": 1, "name": "b"}]
        got = an.ordered_frames(jumbled)
        self.assertEqual([f["index"] for f in got], [0, 1, 2, 4])
        # and the caller's list is left alone
        self.assertEqual([f["index"] for f in jumbled], [4, 0, 2, 1])

    def test_the_gate_scales_with_a_large_object(self):
        # A 1200 px tall person crossing 400 px is a plausible walk; a 60 px
        # distant one crossing the same distance is not. 0.55 * height is
        # what makes the gate mean the same thing at both scales.
        near = [self._at(0, 500.0, h=1200.0), self._at(4, 900.0, h=1200.0)]
        far = [self._at(0, 500.0, h=60.0), self._at(4, 900.0, h=60.0)]
        self.assertEqual(len(an.split_reappearances(near)), 1)
        self.assertEqual(len(an.split_reappearances(far)), 2)


class PointCloudFitting(unittest.TestCase):
    """pcd3d: the floor removal, the proximity grouping and the cylinder fit.

    The expectations here are hand-computed or come from geometry built in the
    test itself, never from running the function and recording what it said.
    """

    # ---- the known radius, which is what makes the cylinder fit possible

    def test_circle_meet_puts_the_centre_exactly_r_from_both_points(self):
        # p=(0,0), q=(0.02,0), r=0.015. Half-chord 0.01, so the offset is
        # sqrt(0.015^2 - 0.01^2) = sqrt(0.000125) = 0.01118034, and both
        # answers are (0.01, +/-0.01118034).
        p, q, r = np.array([0.0, 0.0]), np.array([0.02, 0.0]), 0.015
        sols = p3._circle_meet(p, q, r)
        self.assertEqual(len(sols), 2)
        for c in sols:
            self.assertAlmostEqual(float(np.hypot(*(c - p))), r, places=12)
            self.assertAlmostEqual(float(np.hypot(*(c - q))), r, places=12)
        self.assertAlmostEqual(abs(float(sols[0][1])), 0.01118034, places=7)

    def test_circle_meet_refuses_points_further_apart_than_a_diameter(self):
        # 31 mm apart cannot both sit on a circle of radius 15 mm.
        self.assertEqual(p3._circle_meet(np.array([0.0, 0.0]),
                                         np.array([0.031, 0.0]), 0.015), [])

    def test_circle_meet_gives_a_single_answer_at_exact_tangency(self):
        self.assertEqual(len(p3._circle_meet(np.array([0.0, 0.0]),
                                             np.array([0.030, 0.0]),
                                             0.015)), 1)

    # ---- the spatial index

    def test_within_agrees_with_brute_force_exactly(self):
        rng = np.random.default_rng(3)
        pts = rng.uniform(0.0, 0.05, (300, 3))
        keys, cells = p3._voxel_index(pts, 0.01)
        for i in (0, 7, 150, 299):
            got = sorted(p3._within(pts, keys, cells, i, 0.01).tolist())
            want = sorted(np.flatnonzero(
                np.linalg.norm(pts - pts[i], axis=1) <= 0.01).tolist())
            self.assertEqual(got, want, "point %d" % i)

    # ---- eps has to be a distance, which it was not

    def test_cluster_does_not_join_points_further_apart_than_eps(self):
        # Two tight lines whose nearest points are 9 mm apart. Both fall in
        # ADJACENT 6 mm cells, so the earlier cell-joining version merged
        # them; a real distance test cannot. This is the regression test for
        # the bug that merged two pipes with 17 mm of clearance.
        a = np.zeros((40, 3))
        a[:, 0] = np.linspace(0.0, 0.001, 40)
        b = a + np.array([0.010, 0.0, 0.0])
        cl = p3.cluster(np.vstack([a, b]), eps=0.006, min_points=10)
        self.assertEqual([len(c) for c in cl], [40, 40])

    def test_cluster_still_joins_points_closer_than_eps(self):
        a = np.zeros((40, 3))
        a[:, 0] = np.linspace(0.0, 0.001, 40)
        b = a + np.array([0.004, 0.0, 0.0])
        cl = p3.cluster(np.vstack([a, b]), eps=0.006, min_points=10)
        self.assertEqual([len(c) for c in cl], [80])

    def test_cluster_drops_groups_under_min_points(self):
        a = np.zeros((40, 3))
        a[:, 0] = np.linspace(0.0, 0.001, 40)
        b = a[:5] + np.array([0.050, 0.0, 0.0])
        cl = p3.cluster(np.vstack([a, b]), eps=0.006, min_points=10)
        self.assertEqual([len(c) for c in cl], [40])

    # ---- normals

    def test_normals_on_a_cylinder_point_along_the_radius(self):
        pts = _cyl((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.015, 0.10, 1200, seed=5)
        normals, _ = p3.estimate_normals(pts, 0.006)
        ok = (normals ** 2).sum(axis=1) > 0.0
        radial = pts[ok].copy()
        radial[:, 2] = 0.0
        radial = radial / np.linalg.norm(radial, axis=1)[:, None]
        # Absolute value: PCA fixes a direction, not an orientation.
        align = np.abs((radial * normals[ok]).sum(axis=1))
        self.assertGreater(float(np.median(align)), 0.99)

    def test_normals_are_left_at_zero_rather_than_invented(self):
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        normals, weak = p3.estimate_normals(pts, 0.006)
        self.assertEqual(weak, 3)
        self.assertEqual(float(np.abs(normals).sum()), 0.0)

    # ---- one cylinder

    def test_fit_cylinder_recovers_a_known_axis_and_centre(self):
        axis = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
        centre = np.array([0.10, 0.05, 0.20])
        pts = _cyl(centre, axis, 0.015, 0.12, 900, seed=11)
        normals, _ = p3.estimate_normals(pts, 0.006)
        mask, got, point = p3.fit_cylinder(pts, normals, 0.015, 0.0015, 200)
        self.assertGreater(int(mask.sum()), 700)
        self.assertLess(math.degrees(math.acos(
            min(1.0, abs(float(got @ axis))))), 2.0)
        # The fitted axis LINE must pass within a millimetre of the true
        # centre; where along that line the stored point sits does not matter.
        d = centre - point
        self.assertLess(float(np.linalg.norm(d - (d @ got) * got)), 0.001)

    def test_flat_points_grazing_the_surface_are_refused_on_their_normals(self):
        # A thin sheet standing in the plane y=0 with z near the radius: every
        # one of those points is exactly 15 mm from the x axis, so the
        # DISTANCE test cannot tell them from pipe. Their normals point along
        # y while the radial direction there points along z, 90 degrees apart,
        # and that is the only thing that excludes them.
        #
        # Normals are supplied by hand rather than estimated, so this tests
        # the filter and not the normal estimator. Mutation testing put this
        # test here: dropping `& radial_ok` survived the whole suite.
        rng = np.random.default_rng(81)
        pipe = _cyl((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.015, 0.12, 800, seed=80)
        pipe_n = pipe.copy()
        pipe_n[:, 0] = 0.0
        pipe_n = pipe_n / np.linalg.norm(pipe_n, axis=1)[:, None]

        m = 300
        sheet = np.column_stack([rng.uniform(-0.06, 0.06, m),
                                 np.zeros(m),
                                 rng.uniform(0.0138, 0.0162, m)])
        sheet_n = np.tile(np.array([0.0, 1.0, 0.0]), (m, 1))

        pts = np.vstack([pipe, sheet])
        normals = np.vstack([pipe_n, sheet_n])
        mask, axis, _ = p3.fit_cylinder(pts, normals, 0.015, 0.0015, 200)
        self.assertIsNotNone(axis)
        on_pipe = mask[:len(pipe)].mean()
        on_sheet = mask[len(pipe):].mean()
        self.assertGreater(float(on_pipe), 0.90)
        self.assertLess(float(on_sheet), 0.05,
                        "flat sheet points were counted as pipe: the normal "
                        "consistency test is not doing its job")

    def test_cylinder_box_extents_come_from_the_known_radius(self):
        axis = np.array([0.0, 1.0, 0.0])
        pts = _cyl((0.0, 0.0, 0.0), axis, 0.015, 0.10, 500, seed=31)
        box = p3.cylinder_box(pts, axis, np.zeros(3), 0.015)
        self.assertAlmostEqual(float(box["extents"][1]), 0.030, places=12)
        self.assertAlmostEqual(float(box["extents"][2]), 0.030, places=12)
        self.assertAlmostEqual(float(box["extents"][0]), 0.10, places=2)
        self.assertEqual(box["method"], "cylinder")

    # ---- the whole reason this code path exists

    def test_two_touching_cylinders_become_two_objects(self):
        # Centres exactly one diameter apart, so the two surfaces are in
        # contact and the closest points of the two have ZERO clearance. No
        # proximity setting can separate that, which is checked below before
        # the cylinder fit is asked to do it.
        axis = (1.0, 0.0, 0.0)
        a = _cyl((0.0, 0.000, 0.0), axis, 0.015, 0.12, 900, seed=21)
        b = _cyl((0.0, 0.030, 0.0), axis, 0.015, 0.12, 900, seed=22)
        cloud = np.vstack([a, b])

        blobs = p3.cluster(cloud, eps=0.006, min_points=100)
        self.assertEqual(len(blobs), 1,
                         "proximity must see a single blob, or this test is "
                         "not exercising the case it claims to")

        boxes, _ = p3.segment_cylinders(cloud, 0.015, min_points=200)
        self.assertEqual(len(boxes), 2)
        ys = sorted(float(bx["centre"][1]) for bx in boxes)
        self.assertAlmostEqual(ys[0], 0.000, places=2)
        self.assertAlmostEqual(ys[1], 0.030, places=2)

    def test_nothing_on_a_cylinder_free_scene_looks_like_a_whole_pipe(self):
        # The negative control, and it did NOT pass in its first form. A
        # rectangular slab has no curvature, so the hope was zero fits. What
        # actually happens at min_points=100 is two fits of about 140 points
        # each, both wrapping only 120 degrees of their own axis: the fit
        # latches onto a strip of flat face, which lies close to the surface
        # of SOME cylinder the way any short enough chord does.
        #
        # So the honest property is not "finds nothing", it is "finds nothing
        # that looks like a whole pipe". The arc is what carries that, and
        # this is the test that earned it its place.
        cloud = _flat_scene(seed=41, with_pipe=False)
        boxes, info = p3.fit_boxes(cloud, min_points=100, radius=0.015)
        self.assertEqual(info["mode"], "cylinder")
        for b in boxes:
            self.assertLess(b["arc_deg"], 200.0,
                            "a flat slab produced a fit wrapping %.0f deg, "
                            "which the arc signal was meant to catch"
                            % b["arc_deg"])

    def test_the_arc_gate_clears_a_cylinder_free_scene_completely(self):
        boxes, info = p3.fit_boxes(_flat_scene(seed=41, with_pipe=False),
                                   min_points=100, radius=0.015,
                                   min_arc_deg=200.0)
        self.assertEqual(boxes, [])
        self.assertGreaterEqual(info["thin_arc_rejected"], 1)

    def test_the_arc_gate_keeps_a_real_pipe(self):
        # The other half of the control: a gate that clears the slab must not
        # also throw away the genuine article.
        boxes, _ = p3.fit_boxes(_flat_scene(seed=61), min_points=100,
                                radius=0.015, min_arc_deg=200.0)
        self.assertEqual(len(boxes), 1)
        self.assertGreater(boxes[0]["arc_deg"], 200.0)

    # ---- an infinite model made finite again

    def test_longest_run_keeps_the_longer_side_of_a_gap(self):
        along = np.array([0.0, 0.001, 0.002, 0.050, 0.051])
        self.assertEqual(p3._longest_run(along, 0.010).tolist(),
                         [True, True, True, False, False])

    def test_longest_run_does_not_simply_take_the_first_run(self):
        # The case above has its longest run FIRST, so it passes even if the
        # code just takes run zero. Mutation testing found that: replacing
        # argmax with 0 survived the suite. Here the longer run is second.
        along = np.array([0.0, 0.001, 0.040, 0.041, 0.042])
        self.assertEqual(p3._longest_run(along, 0.010).tolist(),
                         [False, False, True, True, True])

    def test_longest_run_keeps_everything_when_there_is_no_gap(self):
        self.assertTrue(p3._longest_run(
            np.array([0.0, 0.001, 0.002, 0.003]), 0.010).all())

    # ---- the signal that catches a wrong radius

    def test_arc_covered_reads_a_full_ring_as_360(self):
        ang = np.linspace(0.0, 2.0 * math.pi, 400, endpoint=False)
        rad = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(400)])
        self.assertAlmostEqual(
            p3._arc_covered(rad, np.array([1.0, 0.0, 0.0]),
                            np.array([0.0, 1.0, 0.0])), 360.0, places=9)

    def test_arc_covered_reads_a_half_ring_as_180(self):
        ang = np.linspace(0.0, math.pi, 200, endpoint=False)
        rad = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(200)])
        self.assertAlmostEqual(
            p3._arc_covered(rad, np.array([1.0, 0.0, 0.0]),
                            np.array([0.0, 1.0, 0.0])), 180.0, places=9)

    def test_arc_covered_does_not_read_two_opposite_patches_as_full(self):
        # Taking min-to-max would call this 360 degrees. Counting occupied
        # bins is what stops a pipe seen from one side reading as surrounded.
        ang = np.concatenate([np.linspace(-0.1, 0.1, 50),
                              np.linspace(math.pi - 0.1, math.pi + 0.1, 50)])
        rad = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(len(ang))])
        self.assertLess(
            p3._arc_covered(rad, np.array([1.0, 0.0, 0.0]),
                            np.array([0.0, 1.0, 0.0])), 90.0)

    def test_a_rejected_fit_still_gives_up_its_points(self):
        # With the gate above anything reachable, every fit is rejected. If a
        # rejected fit left its points behind, the next pass would find the
        # same object and the loop would never end, so this is a termination
        # test as much as a filtering one.
        pts = _cyl((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.015, 0.12, 900, seed=51)
        boxes, info = p3.segment_cylinders(pts, 0.015, min_points=200,
                                           min_arc_deg=361.0)
        self.assertEqual(boxes, [])
        self.assertGreaterEqual(info["thin_arc_rejected"], 1)
        # The points really have to be consumed. Without this the loop could
        # reject the same object 32 times, hit max_objects and still look
        # tidy from the outside.
        self.assertLess(info["unassigned"], len(pts) // 2)

    # ---- routing and the CLI contract

    def test_fit_boxes_says_which_mode_produced_the_boxes(self):
        cloud = _flat_scene(seed=61)
        boxes, info = p3.fit_boxes(cloud, min_points=100)
        self.assertEqual(info["mode"], "proximity")
        self.assertEqual(len(boxes), 1)
        self.assertIn("roundness", boxes[0])
        self.assertNotIn("arc_deg", boxes[0])

        boxes, info = p3.fit_boxes(cloud, min_points=100, radius=0.015)
        self.assertEqual(info["mode"], "cylinder")
        self.assertEqual(len(boxes), 1)
        self.assertIn("arc_deg", boxes[0])
        self.assertIn("radial_rms", boxes[0])
        self.assertNotIn("roundness", boxes[0])

    def test_the_known_radius_beats_pca_on_a_truncated_shell(self):
        # Removing the floor cuts the bottom off a pipe resting on it, and a
        # PCA box fitted to that shell rides upward because the points it has
        # are no longer symmetric about the axis. Knowing the radius removes
        # that bias, so the cylinder centre must land closer in z.
        cloud = _flat_scene(seed=71)
        prox, _ = p3.fit_boxes(cloud, min_points=100)
        cyl, _ = p3.fit_boxes(cloud, min_points=100, radius=0.015)
        self.assertEqual((len(prox), len(cyl)), (1, 1))
        self.assertLess(abs(float(cyl[0]["centre"][2]) - 0.015),
                        abs(float(prox[0]["centre"][2]) - 0.015))

    def test_a_radius_given_in_millimetres_is_refused(self):
        import sys as _sys
        saved = _sys.argv
        try:
            _sys.argv = ["pcd3d.py", "--pcd", "does-not-exist.pcd",
                         "--cylinder-radius", "15"]
            with self.assertRaises(SystemExit) as caught:
                p3.main()
            self.assertIn("METRES", str(caught.exception))
        finally:
            _sys.argv = saved

    def test_a_binary_pcd_is_refused_rather_than_misparsed(self):
        import os
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".pcd", delete=False,
                                         encoding="utf-8") as fh:
            fh.write("VERSION 0.7\nFIELDS x y z\nPOINTS 1\nDATA binary\n")
            name = fh.name
        try:
            with self.assertRaises(SystemExit) as caught:
                p3.read_pcd(name)
            self.assertIn("ascii", str(caught.exception))
        finally:
            os.unlink(name)


def _decoded(shape, H, W):
    """A mask shape back as a full-frame boolean array."""
    tight, left, top = ck.rle_decode(shape["points"])
    full = np.zeros((H, W), dtype=bool)
    full[top:top + tight.shape[0], left:left + tight.shape[1]] = tight
    return full


def _paint(shapes, H, W):
    """Paint shapes the way CVAT's export does: sorted by z_order (a stable
    sort, so ties keep creation order), and the later shape wins the pixel.
    Returns the label id per pixel, 0 where nothing was painted."""
    import cv2
    out = np.zeros((H, W), np.int32)
    for s in sorted(shapes, key=lambda s: s.get("z_order", 0)):
        if s["type"] == "polygon":
            m = np.zeros((H, W), np.uint8)
            pts = np.round(np.array(s["points"]).reshape(-1, 2)).astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
            out[m.astype(bool)] = s["label_id"]
        elif s["type"] == "mask":
            out[_decoded(s, H, W)] = s["label_id"]
    return out


class Layering(unittest.TestCase):
    """B3: what the export paints, and which shape owns each pixel.

    Measured on fixtures/segtest before the fix. With every shape at z 0,
    CVAT's export painted the road polygon over 9,728 car and 4,275 person
    pixels; the road polygon is an outer contour, so it covers the holes the
    cars sit in. Separately, the rescued walker shared 2,206 px with the bus
    region that had swallowed the walker.
    """

    @staticmethod
    def _square(label, x, y, side, frame=0):
        return ck.polygon(label, frame, [(x, y), (x + side, y),
                                         (x + side, y + side), (x, y + side)])

    def test_outline_area_of_a_square(self):
        self.assertEqual(an.outline_area(self._square(1, 0, 0, 10)), 100.0)

    def test_outline_area_does_not_depend_on_winding(self):
        sq = self._square(1, 0, 0, 10)
        pts = sq["points"]
        rev = [v for i in range(len(pts) // 2 - 1, -1, -1)
               for v in pts[2 * i:2 * i + 2]]
        self.assertEqual(an.outline_area(dict(sq, points=rev)), 100.0)

    def test_outline_area_of_a_triangle(self):
        tri = ck.polygon(1, 0, [(0, 0), (4, 0), (0, 3)])
        self.assertEqual(an.outline_area(tri), 6.0)

    def test_outline_area_of_a_mask_counts_its_set_pixels_only(self):
        m = np.zeros((20, 20), dtype=bool)
        m[5, 5:9] = True
        m[6, 5] = True
        # Five pixels in a 4x2 crop. The crop bounds (5, 5, 8, 6) sit in
        # points too, and counting them, or the off-runs, gives another number.
        self.assertEqual(an.outline_area(ck.mask_shape(1, 0, m)), 5.0)

    def test_a_shape_inside_another_is_drawn_above_it(self):
        car = self._square(2, 30, 30, 10)      # created first: the bad order
        road = self._square(1, 0, 0, 100)
        an.layer_by_area([car, road])
        self.assertGreater(car["z_order"], road["z_order"])

    def test_three_deep_nesting_rises_inward(self):
        person = self._square(3, 34, 34, 2)
        road = self._square(1, 0, 0, 100)
        car = self._square(2, 30, 30, 10)
        an.layer_by_area([person, road, car])
        self.assertLess(road["z_order"], car["z_order"])
        self.assertLess(car["z_order"], person["z_order"])

    def test_containment_is_never_inverted(self):
        # Random chains of strictly nested squares, handed over in random
        # order. Whatever the order, each must land above the one around it.
        rng = np.random.default_rng(5)
        for _ in range(40):
            boxes, x, y, side = [], 0, 0, 400
            while side > 4:
                boxes.append((x, y, side))
                d = int(rng.integers(1, side // 4 + 1))
                x, y = x + d, y + d
                side = side - 2 * d - int(rng.integers(0, 2))
            shapes = [self._square(i + 1, bx, by, bs)
                      for i, (bx, by, bs) in enumerate(boxes)]
            an.layer_by_area([shapes[i] for i in rng.permutation(len(shapes))])
            zs = [s["z_order"] for s in shapes]          # outermost first
            self.assertEqual(zs, sorted(zs))
            self.assertEqual(len(set(zs)), len(zs))

    def test_z_values_are_distinct_and_start_at_zero(self):
        shapes = [self._square(1, 20 * i, 0, 5 + i) for i in range(6)]
        an.layer_by_area(shapes)
        self.assertEqual(sorted(s["z_order"] for s in shapes), list(range(6)))

    def test_equal_areas_keep_creation_order(self):
        # Determinism: the same input has to give the same layers every run.
        a, b = self._square(1, 0, 0, 10), self._square(2, 50, 0, 10)
        an.layer_by_area([a, b])
        self.assertEqual((a["z_order"], b["z_order"]), (0, 1))

    def test_the_export_paints_the_car_not_the_road_over_it(self):
        H, W = 60, 80
        car = np.zeros((H, W), dtype=bool)
        car[30:45, 30:55] = True
        road = np.zeros((H, W), dtype=bool)
        road[20:60, :] = True
        road &= ~car                    # the segmenter's road has a car hole
        shapes = (an.mask_shapes("seg", 2, 0, car, 20, 0.0015)
                  + an.mask_shapes("seg", 1, 0, road, 20, 0.0015))
        self.assertEqual(_paint(shapes, H, W)[37, 42], 1,
                         "precondition: at z 0 the road paints over the car")
        an.layer_by_area(shapes)
        self.assertEqual(_paint(shapes, H, W)[37, 42], 2)

    def test_a_rescue_never_takes_pixels_a_person_region_holds(self):
        mk = np.zeros((10, 10), dtype=bool)
        mk[2:8, 2:8] = True                         # 36
        held = np.zeros((10, 10), dtype=bool)
        held[2:4, 2:8] = True                       # 12 of them
        got = an.settle_rescue(mk, held)
        self.assertEqual(int(got.sum()), 24)
        self.assertFalse((got & held).any())

    def test_a_rescue_respects_the_bottom_cut(self):
        mk = np.zeros((10, 10), dtype=bool)
        mk[2:8, 2:8] = True
        got = an.settle_rescue(mk, np.zeros((10, 10), dtype=bool), cut=6)
        self.assertEqual(int(got.sum()), 24)        # rows 2..5 survive
        self.assertFalse(got[6:].any())

    def test_settle_rescue_leaves_its_inputs_alone(self):
        mk = np.zeros((10, 10), dtype=bool)
        mk[2:8, 2:8] = True
        held = np.zeros((10, 10), dtype=bool)
        held[2:4, 2:8] = True
        saved = mk.copy(), held.copy()
        an.settle_rescue(mk, held, cut=6)
        self.assertTrue(np.array_equal(mk, saved[0]))
        self.assertTrue(np.array_equal(held, saved[1]))

    def test_mask_shapes_drops_a_mask_below_min_area(self):
        m = np.zeros((20, 20), dtype=bool)
        m[0:3, 0:3] = True                          # 9 px
        self.assertEqual(an.mask_shapes("segmask", 1, 0, m, 10, 0.0015), [])
        self.assertEqual(len(an.mask_shapes("segmask", 1, 0, m, 9, 0.0015)), 1)

    def test_mask_shapes_gives_one_polygon_per_piece(self):
        m = np.zeros((40, 40), dtype=bool)
        m[2:12, 2:12] = True
        m[20:35, 20:35] = True
        got = an.mask_shapes("seg", 1, 0, m, 20, 0.0015)
        self.assertEqual([s["type"] for s in got], ["polygon", "polygon"])

    def test_z_order_must_be_a_whole_number(self):
        # A numpy integer is refused too: json cannot serialise one, so it
        # would fail at the push with no shape named.
        for bad in (2.5, True, "3", np.int64(3)):
            sh = self._square(1, 0, 0, 10)
            sh["z_order"] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                ck.validate_shapes([sh])
        sh = self._square(1, 0, 0, 10)
        sh["z_order"] = 7
        ck.validate_shapes([sh])


class SegAdapterFrame(unittest.TestCase):
    """adapter_seg's own per-frame wiring, run with stand-in models.

    Each helper above can be right while the adapter wires them wrongly: it
    can forget to take the rescued pixels away from the bus, take them even
    when the rescue was never drawn, or never call layer_by_area. Those are
    the failures this class is for. Every model is replaced by a stub that
    returns a hand-made answer for one synthetic frame, so it runs in
    milliseconds with no weights, no network and no GPU.
    """

    H, W = 60, 80

    def _run(self, task, regions, persons=(), judge_person=None, extra=(),
             labels=(), knows=(), semantic=None, **over):
        import contextlib
        import io
        import sys
        import types
        from unittest import mock

        H, W = self.H, self.W
        names = []
        for n, _ in regions:
            if n not in names:
                names.append(n)
        seg = np.zeros((H, W), np.int64)
        infos = []
        for k, (n, m) in enumerate(regions, start=1):
            seg[m] = k
            infos.append({"id": k, "label_id": names.index(n)})
        if semantic is not None:
            # The semantic path instead: a Cityscapes class index per pixel,
            # from which the adapter cuts one region per class.
            seg = np.asarray(semantic)
            names = list(an.CITYSCAPES19)

        class Seg:
            def cpu(self):
                return self

            def numpy(self):
                return seg

        class Proc:
            def __call__(self, images=None, return_tensors=None):
                return types.SimpleNamespace(to=lambda dev: {})

            def post_process_panoptic_segmentation(self, out, target_sizes=None):
                return [{"segmentation": Seg(), "segments_info": infos}]

        class Model:
            config = types.SimpleNamespace(id2label=dict(enumerate(names)))

            def to(self, dev):
                return self

            def eval(self):
                return self

            def __call__(self, **kw):
                return types.SimpleNamespace(logits=None)

        class Upsampled:                 # what the semantic path takes the argmax of
            def argmax(self, dim=None):
                return [Seg()]

        tf = types.ModuleType("transformers")
        tf.AutoImageProcessor = types.SimpleNamespace(
            from_pretrained=lambda n: Proc())
        tf.Mask2FormerForUniversalSegmentation = types.SimpleNamespace(
            from_pretrained=lambda n: Model())
        tf.SegformerForSemanticSegmentation = types.SimpleNamespace(
            from_pretrained=lambda n: Model())
        tf.SegformerImageProcessor = types.SimpleNamespace(
            from_pretrained=lambda n: Proc())

        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch.no_grad = contextlib.nullcontext
        torch.nn = types.SimpleNamespace(functional=types.SimpleNamespace(
            interpolate=lambda logits, **kw: Upsampled()))

        kinds = ["person"] + sorted({e[0] for e in extra} | set(knows))

        class Box:
            def __init__(self, cls, p):
                self.cls, self.xyxy, self.conf = cls, [list(p[:4])], p[4]

        class Yolo:
            names = dict(enumerate(kinds))

            def __init__(self, weights):
                pass

            def predict(self, img, conf=0.25, verbose=False):
                found = [Box(0, p) for p in persons if p[4] >= conf]
                found += [Box(kinds.index(e[0]), e[1:]) for e in extra
                          if e[5] >= conf]
                return [types.SimpleNamespace(boxes=found)]

        ul = types.ModuleType("ultralytics")
        ul.YOLO = Yolo

        jp = (np.zeros((H, W), dtype=bool) if judge_person is None
              else judge_person)
        judge = np.where(jp, an.CITYSCAPES19.index("person"), 0)

        a = types.SimpleNamespace(
            task=task, ensemble=[],
            model=("nvidia/segformer-stub" if semantic is not None
                   else "facebook/mask2former-stub"),
            wanted=None, corroborate_classes=["person"], strict_classes=[],
            corroborate_model="stub.pt", corroborate_conf=0.05,
            recover_misses=True, recover_model="stub-segformer",
            recover_conf=0.25, recover_min_share=0.30, trust_weights=False,
            min_area=20.0, epsilon=0.0015, ignore_bottom=0.0,
            min_agreement=0.0)
        for k, v in over.items():
            setattr(a, k, v)
        label_map = {n: i + 1
                     for i, n in enumerate(sorted(set(names) | {"person"} | set(labels)))}
        frames = [{"index": 0, "name": "stub.png", "width": W, "height": H,
                   "load": lambda: np.zeros((H, W, 3), np.uint8)}]
        err = io.StringIO()
        with mock.patch.dict(sys.modules, {"transformers": tf, "torch": torch,
                                           "ultralytics": ul}), \
                mock.patch.object(an, "load_semantic",
                                  lambda m, dev: (lambda img: judge)), \
                mock.patch.object(an, "resolve_weights", lambda w, t: w), \
                contextlib.redirect_stderr(err):
            shapes, self.totals = an.adapter_seg(frames, label_map, a)
        return shapes, label_map, err.getvalue()

    def _bus_and_walker(self):
        # The fixture case in miniature: the panoptic model merged a walker
        # into the neighbouring bus, the detector boxes the walker, and the
        # second segmenter outlines the walker.
        H, W = self.H, self.W
        bus = np.zeros((H, W), dtype=bool)
        bus[10:50, 10:70] = True
        walker = np.zeros((H, W), dtype=bool)
        walker[15:45, 60:70] = True
        road = np.zeros((H, W), dtype=bool)
        road[50:, :] = True
        return bus, walker, road

    def test_the_rescued_walker_and_the_bus_never_share_a_pixel(self):
        bus, walker, road = self._bus_and_walker()
        shapes, lm, err = self._run("segmask", [("bus", bus), ("road", road)],
                                    persons=[(60, 15, 70, 45, 0.6)],
                                    judge_person=walker)
        people = [s for s in shapes if s["label_id"] == lm["person"]]
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0]["score"], an.SCORE_REVIEW)
        stack = np.stack([_decoded(s, self.H, self.W) for s in shapes])
        self.assertLessEqual(int(stack.sum(axis=0).max()), 1,
                             "two masks claim one pixel")
        got_bus = [_decoded(s, self.H, self.W) for s in shapes
                   if s["label_id"] == lm["bus"]]
        self.assertEqual(len(got_bus), 1)
        # The bus gave up exactly the walker: nothing lost, nothing added.
        self.assertTrue(np.array_equal(
            got_bus[0] | _decoded(people[0], self.H, self.W), bus))
        self.assertIn("1 recovered", err)

    def test_a_rescue_leaves_an_existing_person_region_its_pixels(self):
        bus, walker, road = self._bus_and_walker()
        head = np.zeros((self.H, self.W), dtype=bool)
        head[15:18, 60:63] = True        # 9 px: 3% of the box, still an orphan
        shapes, lm, _ = self._run(
            "segmask", [("bus", bus), ("road", road), ("person", head)],
            persons=[(60, 15, 70, 45, 0.6)], judge_person=walker,
            min_area=5.0)
        people = [_decoded(s, self.H, self.W) for s in shapes
                  if s["label_id"] == lm["person"]]
        self.assertEqual(sorted(int(p.sum()) for p in people), [9, 291])
        stack = np.stack([_decoded(s, self.H, self.W) for s in shapes])
        self.assertLessEqual(int(stack.sum(axis=0).max()), 1)

    def test_a_rescue_too_small_to_draw_takes_nothing_and_is_reported(self):
        bus, walker, road = self._bus_and_walker()
        shapes, lm, err = self._run("segmask", [("bus", bus), ("road", road)],
                                    persons=[(60, 15, 70, 45, 0.6)],
                                    judge_person=walker, min_area=400.0)
        self.assertFalse([s for s in shapes if s["label_id"] == lm["person"]])
        got_bus = [_decoded(s, self.H, self.W) for s in shapes
                   if s["label_id"] == lm["bus"]]
        self.assertTrue(np.array_equal(got_bus[0], bus),
                        "the bus lost pixels to a person nobody drew")
        self.assertIn("1 left to draw by hand", err)

    def test_only_a_drawn_rescue_takes_pixels_when_another_is_not(self):
        # The case above alone cannot catch pixels taken for an undrawable
        # rescue: with nothing rescued the regions skip the subtraction
        # entirely. It shows only when one rescue is drawn and one is not,
        # which is how the mutation harness found the gap.
        bus, walker, road = self._bus_and_walker()
        small = np.zeros((self.H, self.W), dtype=bool)
        small[20:30, 20:26] = True                      # 60 px
        shapes, lm, err = self._run(
            "segmask", [("bus", bus), ("road", road)],
            persons=[(20, 20, 26, 30, 0.6), (60, 15, 70, 45, 0.6)],
            judge_person=walker | small, min_area=100.0)
        people = [_decoded(s, self.H, self.W) for s in shapes
                  if s["label_id"] == lm["person"]]
        self.assertEqual([int(p.sum()) for p in people], [300])
        got_bus = [_decoded(s, self.H, self.W) for s in shapes
                   if s["label_id"] == lm["bus"]]
        self.assertTrue(np.array_equal(got_bus[0], bus & ~walker),
                        "the bus gave up pixels of the person nobody drew")
        self.assertIn("1 recovered", err)
        self.assertIn("1 left to draw by hand", err)

    def _two_piece_bus(self):
        # B9b in miniature: a segment that is a real bus in one place and a
        # stray piece somewhere else. The detector boxes only the real bus.
        bus = np.zeros((self.H, self.W), dtype=bool)
        bus[10:30, 10:40] = True
        bus[40:52, 55:75] = True
        return bus

    def test_a_stray_piece_of_a_confirmed_region_lands_in_review(self):
        shapes, lm, err = self._run(
            "seg", [("bus", self._two_piece_bus())],
            extra=[("bus", 10, 10, 41, 31, 0.8)],
            corroborate_classes=["person", "bus"], min_area=20.0)
        scores = sorted(s["score"] for s in shapes if s["label_id"] == lm["bus"])
        self.assertEqual(scores, [an.SCORE_REVIEW, an.SCORE_CONFIRMED])
        self.assertIn("1 piece(s) of confirmed regions left for review", err)

    def test_segmask_keeps_one_verdict_for_the_whole_region(self):
        # A mask's points are run lengths, not coordinates. Read as a box they
        # make one huge rectangle that swallows any detector box, so a leak
        # would still say "confirmed" here and pass on luck; the mutation
        # harness found exactly that. The spy turns any call into a failure.
        from unittest import mock
        with mock.patch.object(an, "piece_score",
                               side_effect=AssertionError("piece_score ran on a mask")):
            shapes, lm, _ = self._run(
                "segmask", [("bus", self._two_piece_bus())],
                extra=[("bus", 10, 10, 41, 31, 0.8)],
                corroborate_classes=["person", "bus"], min_area=20.0)
        got = [s for s in shapes if s["label_id"] == lm["bus"]]
        self.assertEqual([s["score"] for s in got], [an.SCORE_CONFIRMED])

    def test_piece_box_reads_pixel_edges_as_inclusive_pixels(self):
        self.assertEqual(an.piece_box([2.0, 4.0, 5.0, 4.0, 5.0, 6.0, 2.0, 6.0]),
                         (2, 4, 4, 5))
        self.assertEqual(an.piece_box([2.0, 4.0, 4.3, 4.0, 4.3, 6.0]),
                         (2, 4, 4, 5))

    def test_a_car_on_the_road_exports_as_car(self):
        H, W = self.H, self.W
        car = np.zeros((H, W), dtype=bool)
        car[30:45, 30:55] = True
        road = np.zeros((H, W), dtype=bool)
        road[20:, :] = True
        road &= ~car
        # The car comes first: the order that let the road paint over it.
        shapes, lm, _ = self._run("seg", [("car", car), ("road", road)])
        painted = _paint(shapes, H, W)
        self.assertEqual(painted[37, 42], lm["car"])
        self.assertEqual(painted[25, 5], lm["road"])
        self.assertEqual(sorted(s["z_order"] for s in shapes),
                         list(range(len(shapes))))

    # ---- class repair: riders, and which two-wheeler (backlog P5) ----

    # Everything the repair needs switched on: the detector checks all four
    # classes, the job has a label for each, the detector knows both kinds.
    ON = dict(corroborate_classes=["person", "rider", "bicycle", "motorcycle"],
              labels=("rider", "bicycle", "motorcycle"), knows=("bicycle", "motorcycle"))

    def _rider(self):
        # Someone on a motorbike as the two models see it: the segmenter's
        # person region, the detector's person box round it, and its
        # motorcycle box under it in riding position (an.riding).
        person = np.zeros((self.H, self.W), dtype=bool)
        person[10:50, 40:60] = True
        return person, (40, 10, 60, 50), (38, 28, 62, 52)

    def _scooter(self):
        # A two-wheeler region clear of the rider above, and a box that fits it.
        scooter = np.zeros((self.H, self.W), dtype=bool)
        scooter[30:52, 5:29] = True
        return scooter, (5, 30, 29, 52)

    def test_a_person_on_a_boxed_motorbike_is_written_as_rider(self):
        person, pbox, bike = self._rider()
        shapes, lm, err = self._run("segmask", [("person", person)],
                                    persons=[pbox + (0.9,)],
                                    extra=[("motorcycle",) + bike + (0.7,)], **self.ON)
        self.assertEqual([s["label_id"] for s in shapes], [lm["rider"]])
        self.assertEqual(shapes[0]["score"], an.SCORE_CONFIRMED)
        self.assertTrue(np.array_equal(_decoded(shapes[0], self.H, self.W), person))
        self.assertIn("1 person region(s) on a two-wheeler written as rider, 0 of them", err)
        self.assertIn("rider: 1 confirmed by the detector, 0 left for review", err)
        self.assertEqual(self.totals, {"rider": 1})      # what --stats prints

    def test_a_rider_on_thin_evidence_is_scored_for_review(self):
        person, pbox, bike = self._rider()
        shapes, lm, err = self._run("segmask", [("person", person)],
                                    persons=[pbox + (0.9,)],
                                    extra=[("motorcycle",) + bike + (0.3,)], **self.ON)
        self.assertEqual([(s["label_id"], s["score"]) for s in shapes],
                         [(lm["rider"], an.SCORE_REVIEW)])
        self.assertIn("written as rider, 1 of them on thin evidence and scored 0.4", err)
        self.assertIn("rider: 0 confirmed by the detector, 1 left for review", err)
        self.assertIn("Filters -> Score < 0.5", err)

    def test_every_piece_of_a_thin_rider_is_for_review(self):
        # In seg each piece of a CONFIRMED region answers for itself. A rider
        # on thin evidence is not confirmed, so no piece of it may say 1.0.
        person, pbox, bike = self._rider()
        person[20:30, 5:15] = True                       # a second piece, off the box
        scores = {}
        for conf in (0.7, 0.3):
            shapes, lm, _ = self._run("seg", [("person", person)],
                                      persons=[pbox + (0.9,)],
                                      extra=[("motorcycle",) + bike + (conf,)], **self.ON)
            self.assertEqual({s["label_id"] for s in shapes}, {lm["rider"]})
            scores[conf] = sorted(s["score"] for s in shapes)
        self.assertEqual(scores[0.7], [an.SCORE_REVIEW, an.SCORE_CONFIRMED])
        self.assertEqual(scores[0.3], [an.SCORE_REVIEW, an.SCORE_REVIEW])

    def test_nobody_is_a_rider_without_a_two_wheeler_or_a_rider_label(self):
        person, pbox, bike = self._rider()
        # no two-wheeler boxed
        shapes, lm, err = self._run("segmask", [("person", person)],
                                    persons=[pbox + (0.9,)], **self.ON)
        self.assertEqual([(s["label_id"], s["score"]) for s in shapes],
                         [(lm["person"], an.SCORE_CONFIRMED)])
        self.assertNotIn("written as", err)
        # a job with no rider label has nowhere to write one
        shapes, lm, err = self._run(
            "segmask", [("person", person)], persons=[pbox + (0.9,)],
            extra=[("motorcycle",) + bike + (0.7,)],
            **dict(self.ON, labels=("bicycle", "motorcycle")))
        self.assertEqual([s["label_id"] for s in shapes], [lm["person"]])
        self.assertNotIn("written as", err)

    def test_the_repair_stays_inside_what_the_detector_checks(self):
        person, pbox, bike = self._rider()
        scooter, sbox = self._scooter()
        frame = [("person", person), ("bicycle", scooter)]
        found = dict(persons=[pbox + (0.9,)],
                     extra=[("motorcycle",) + bike + (0.7,), ("motorcycle",) + sbox + (0.8,)])
        # with everything checked, both are corrected
        shapes, lm, _ = self._run("segmask", frame, **dict(found, **self.ON))
        self.assertEqual(sorted(s["label_id"] for s in shapes),
                         sorted([lm["rider"], lm["motorcycle"]]))
        # rider not checked: the person stays. motorcycle not checked: the bicycle stays
        # likewise with person itself unchecked
        for checked, kept in ((["person", "bicycle", "motorcycle"], "person"),
                              (["rider", "bicycle", "motorcycle"], "person"),
                              (["person", "rider", "bicycle"], "bicycle")):
            shapes, lm, _ = self._run(
                "segmask", frame, **dict(found, **dict(self.ON, corroborate_classes=checked)))
            self.assertIn(lm[kept], [s["label_id"] for s in shapes], checked)
        # and the switch turns both off
        shapes, lm, err = self._run("segmask", frame, repair_classes=False,
                                    **dict(found, **self.ON))
        self.assertEqual(sorted(s["label_id"] for s in shapes),
                         sorted([lm["person"], lm["bicycle"]]))
        self.assertNotIn("written as", err)

    def test_a_bicycle_only_a_motorcycle_box_covers_is_written_as_motorcycle(self):
        scooter, sbox = self._scooter()
        shapes, lm, err = self._run("segmask", [("bicycle", scooter)],
                                    extra=[("motorcycle",) + sbox + (0.9,)], **self.ON)
        # for review even at 0.9: the two cyclos it got wrong scored 0.66 and 0.72
        self.assertEqual([(s["label_id"], s["score"]) for s in shapes],
                         [(lm["motorcycle"], an.SCORE_REVIEW)])
        self.assertIn("1 two-wheeler region(s) written as the class the detector saw "
                      "(1 bicycle to motorcycle), scored 0.4 for review", err)
        self.assertIn("motorcycle: 0 confirmed by the detector, 1 left for review", err)
        self.assertEqual(self.totals, {"motorcycle": 1})

    def test_a_job_without_the_other_label_keeps_the_region_as_it_is(self):
        # Renamed into a label the job does not have, the region would vanish.
        scooter, sbox = self._scooter()
        shapes, lm, err = self._run("segmask", [("bicycle", scooter)],
                                    extra=[("motorcycle",) + sbox + (0.9,)],
                                    **dict(self.ON, labels=("rider", "bicycle")))
        self.assertEqual([s["label_id"] for s in shapes], [lm["bicycle"]])
        self.assertNotIn("written as", err)

    def test_a_strict_two_wheeler_is_corrected_before_it_can_be_dropped(self):
        # Strict bicycle drops a bicycle that no bicycle box confirms. This
        # one is a motorbike the detector does see, so it is kept, as that.
        scooter, sbox = self._scooter()
        shapes, lm, _ = self._run(
            "segmask", [("bicycle", scooter)], extra=[("motorcycle",) + sbox + (0.9,)],
            strict_classes=["bicycle", "motorcycle"],
            **dict(self.ON, corroborate_classes=["person", "rider"]))
        self.assertEqual([(s["label_id"], s["score"]) for s in shapes],
                         [(lm["motorcycle"], an.SCORE_REVIEW)])

    def test_the_vouching_floor_reaches_the_repair(self):
        # At --corroborate-conf 0.3 a bicycle box at 0.27 vouches for nothing,
        # so it does not stand in the motorcycle box's way either.
        scooter, sbox = self._scooter()
        shapes, lm, _ = self._run(
            "segmask", [("bicycle", scooter)],
            extra=[("motorcycle",) + sbox + (0.9,), ("bicycle",) + sbox + (0.27,)],
            corroborate_conf=0.3, **self.ON)
        self.assertEqual([s["label_id"] for s in shapes], [lm["motorcycle"]])

    def test_a_run_with_no_detector_repairs_nothing_and_does_not_fall_over(self):
        # Nothing checked and no rescue: the detector is never loaded, and
        # the repair must not reach for it.
        person, pbox, bike = self._rider()
        shapes, lm, err = self._run(
            "segmask", [("person", person)], persons=[pbox + (0.9,)],
            extra=[("motorcycle",) + bike + (0.7,)], recover_misses=False,
            **dict(self.ON, corroborate_classes=[]))
        self.assertEqual([s["label_id"] for s in shapes], [lm["person"]])
        self.assertNotIn("written as", err)

    def test_a_bicycle_with_a_bicycle_box_on_it_keeps_its_class(self):
        scooter, sbox = self._scooter()
        shapes, lm, err = self._run(
            "segmask", [("bicycle", scooter)],
            extra=[("motorcycle",) + sbox + (0.9,), ("bicycle",) + sbox + (0.06,)], **self.ON)
        self.assertEqual([(s["label_id"], s["score"]) for s in shapes],
                         [(lm["bicycle"], an.SCORE_CONFIRMED)])
        self.assertNotIn("written as", err)

    def test_a_detector_with_one_kind_of_two_wheeler_renames_nothing(self):
        # It can never box the other kind, so "no box of its own kind" would
        # be true of every region and prove nothing.
        scooter, sbox = self._scooter()
        shapes, lm, _ = self._run("segmask", [("bicycle", scooter)],
                                  extra=[("motorcycle",) + sbox + (0.9,)],
                                  **dict(self.ON, knows=()))
        self.assertEqual([s["label_id"] for s in shapes], [lm["bicycle"]])

    def test_a_detector_with_a_rider_class_of_its_own_is_not_second_guessed(self):
        # One trained on BDD100K says rider itself. The box rule was measured
        # with a detector that cannot, and stands down for one that can.
        person, pbox, bike = self._rider()
        shapes, lm, err = self._run(
            "segmask", [("person", person)], persons=[pbox + (0.9,)],
            extra=[("motorcycle",) + bike + (0.7,)],
            **dict(self.ON, knows=("bicycle", "motorcycle", "rider")))
        self.assertEqual([s["label_id"] for s in shapes], [lm["person"]])
        self.assertNotIn("written as", err)

    def test_classes_filters_by_the_class_that_is_written(self):
        scooter, sbox = self._scooter()
        found = dict(extra=[("motorcycle",) + sbox + (0.9,)], **self.ON)
        shapes, lm, _ = self._run("segmask", [("bicycle", scooter)],
                                  wanted={"motorcycle"}, **found)
        self.assertEqual([s["label_id"] for s in shapes], [lm["motorcycle"]])
        shapes, lm, _ = self._run("segmask", [("bicycle", scooter)],
                                  wanted={"bicycle"}, **found)
        self.assertEqual(shapes, [])

    def test_a_renamed_region_is_voted_on_as_the_segmenter_proposed_it(self):
        # The judge here calls the pixels person, as the segmenter did. Asked
        # about "rider" it would agree with none of them and vote the rider out.
        person, pbox, bike = self._rider()
        shapes, lm, _ = self._run("segmask", [("person", person)],
                                  persons=[pbox + (0.9,)],
                                  extra=[("motorcycle",) + bike + (0.7,)],
                                  judge_person=person, ensemble=["a-judge"],
                                  min_agreement=0.5, **self.ON)
        self.assertEqual([s["label_id"] for s in shapes], [lm["rider"]])

    def test_the_semantic_path_is_never_repaired(self):
        # There one region is a whole class, every person in the frame at
        # once, and a rider among them must not rename the lot.
        person, pbox, bike = self._rider()
        sem = np.where(person, an.CITYSCAPES19.index("person"),
                       an.CITYSCAPES19.index("road"))
        shapes, lm, err = self._run("segmask", [], persons=[pbox + (0.9,)],
                                    extra=[("motorcycle",) + bike + (0.7,)],
                                    semantic=sem, **self.ON)
        self.assertEqual(sorted(s["label_id"] for s in shapes),
                         sorted([lm["person"], lm["road"]]))
        self.assertNotIn("written as", err)

    def test_a_rider_the_detector_boxes_is_not_a_missed_person(self):
        # Measured on 36 street photos: 58 people "left to draw by hand", 49
        # of them riders the segmenter had outlined, as rider.
        rider, pbox, _ = self._rider()
        shapes, lm, err = self._run("segmask", [("rider", rider)],
                                    persons=[pbox + (0.9,)])
        self.assertEqual([s["label_id"] for s in shapes], [lm["rider"]])
        self.assertIn("0 recovered", err)
        self.assertIn("0 left to draw by hand", err)
        self.assertNotIn("the detector sees a person", err)

    def test_a_rescue_never_takes_a_rider_s_pixels(self):
        # The second segmenter calls the same pixels person. Rescued, that
        # would be a duplicate person and a rider region left with nothing.
        rider, pbox, _ = self._rider()
        shapes, lm, err = self._run("segmask", [("rider", rider)],
                                    persons=[pbox + (0.9,)], judge_person=rider)
        self.assertEqual([s["label_id"] for s in shapes], [lm["rider"]])
        self.assertTrue(np.array_equal(_decoded(shapes[0], self.H, self.W), rider))
        self.assertIn("0 recovered", err)


class ThingCorroboration(unittest.TestCase):
    """B9: vehicles are checked by the detector too, not only people.

    Measured on segtest, every car/bus/truck/train region labelled by eye:
    the detector left 3 of 37 unconfirmed, and all 3 were wrong (a kiosk
    called truck, a city bus called train, part of the kiosk's cart called
    car). No correct vehicle region was left unconfirmed.
    """

    def test_the_default_checks_every_class_a_detector_can_name(self):
        self.assertEqual(set(an.csv_list(an.DEFAULT_CORROBORATE)),
                         set(an.CORROBORATORS))

    def test_the_demo_harness_uses_the_same_default(self):
        import demo
        self.assertEqual(set(demo.Args("segmask", "m").corroborate_classes),
                         set(an.CORROBORATORS))

    def test_one_polygon_simplification_default_everywhere(self):
        # B13 measured 0.0007 against CVAT's rasteriser; a harness still on
        # the old 0.0015 would quietly draw coarser polygons than the CLI.
        import demo
        self.assertEqual(an.DEFAULT_EPSILON, 0.0007)
        self.assertEqual(demo.Args("seg", "m").epsilon, an.DEFAULT_EPSILON)
        import os
        here = os.path.dirname(os.path.abspath(an.__file__))
        with open(os.path.join(here, "localcheck.py"), encoding="utf-8") as fh:
            self.assertIn("default=an.DEFAULT_EPSILON", fh.read())

    def test_a_bus_box_does_not_vouch_for_a_train(self):
        # The measured case: a city bus the segmenter called train. The
        # detector boxed it as a bus, which must not confirm a train.
        box = (100, 100, 200, 180)
        dets = {"bus": [[100.0, 100.0, 201.0, 181.0]]}
        verdict, score = an.region_verdict("train", box, dets,
                                           check={"train"}, strict=set())
        self.assertEqual((verdict, score), ("review", an.SCORE_REVIEW))

    def test_a_car_box_confirms_a_car(self):
        box = (10, 10, 50, 40)
        dets = {"car": [[10.0, 10.0, 51.0, 41.0]]}
        self.assertEqual(an.region_verdict("car", box, dets, check={"car"},
                                           strict=set()),
                         ("confirmed", an.SCORE_CONFIRMED))


class PixelOutline(unittest.TestCase):
    """B3b: polygons in the pixel convention CVAT's export reads.

    CVAT's export rasterises a polygon with pycocotools, which keeps pixel
    (i, j) when its centre (i + 0.5, j + 0.5) is inside. The check here uses
    cv2.pointPolygonTest on those centres: the same rule, different code, so
    a bug in our outline cannot hide behind the library it is meant for.
    """

    @staticmethod
    def _by_centres(polys, H, W):
        """Pixels whose centre is strictly inside any polygon; also counts
        centres lying exactly ON an edge, which an exact outline never has."""
        import cv2
        got = np.zeros((H, W), dtype=bool)
        on_edge = 0
        for pts in polys:
            c = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
            for j in range(H):
                for i in range(W):
                    r = cv2.pointPolygonTest(c, (i + 0.5, j + 0.5), False)
                    if r > 0:
                        got[j, i] = True
                    elif r == 0:
                        on_edge += 1
        return got, on_edge

    def test_a_block_is_outlined_on_its_pixel_edges(self):
        m = np.zeros((10, 10), dtype=bool)
        m[4:6, 2:5] = True                     # rows 4-5, columns 2-4
        polys = an.mask_to_polygons(m, 1, 0.0015)
        self.assertEqual(len(polys), 1)
        xy = np.asarray(polys[0])
        self.assertEqual((xy[:, 0].min(), xy[:, 1].min()), (2.0, 4.0))
        self.assertEqual((xy[:, 0].max(), xy[:, 1].max()), (5.0, 6.0))

    def test_centre_sampling_gives_back_exactly_the_same_pixels(self):
        m = np.zeros((16, 16), dtype=bool)
        m[3:10, 3:6] = True                    # an L: an upright bar ...
        m[7:10, 6:12] = True                   # ... and a foot
        got, on_edge = self._by_centres(an.mask_to_polygons(m, 1, 0.0015), 16, 16)
        self.assertEqual(on_edge, 0, "a pixel centre sits on the outline")
        self.assertTrue(np.array_equal(got, m))

    def test_a_self_crossing_outline_is_repaired_not_halved(self):
        # A bow-tie: two triangles of area 25 meeting at (5, 5). Filled as is,
        # a crossing ring loses a lobe; repaired, both survive.
        bow = [(0, 0), (10, 10), (10, 0), (0, 10)]
        out = an.pixel_outline(bow, 1)
        from shapely.geometry import Polygon
        self.assertTrue(all(Polygon(p).is_valid for p in out))
        self.assertGreater(sum(Polygon(p).area for p in out), 50.0)

    def test_a_piece_under_min_area_is_dropped(self):
        tiny = [(0, 0), (2, 0), (2, 2), (0, 2)]      # grows to 3 x 3 = 9 px2
        self.assertEqual(an.pixel_outline(tiny, 50), [])
        self.assertEqual(len(an.pixel_outline(tiny, 5)), 1)

    def test_a_sharp_corner_never_pokes_past_the_frame(self):
        # A thin triangle whose tip sits on the last column and the last row.
        # Grown and mitred, the tip reaches about half a pixel past the frame;
        # the clip has to bring it back to the edge exactly. The first version
        # of this test used a pixel wedge, whose tip traced as a one-pixel
        # spike that never overshot, so deleting the clip changed nothing and
        # the mutation harness said so.
        W, H = 60, 40
        right = [(0.0, 0.0), (W - 1.0, 5.0), (0.0, 10.0)]
        free = an.pixel_outline(right, 1)                 # control: no clip
        self.assertGreater(max(p[0] for poly in free for p in poly), W)
        clipped = an.pixel_outline(right, 1, W, H)
        self.assertEqual(max(p[0] for poly in clipped for p in poly), float(W))
        down = [(0.0, 0.0), (5.0, H - 1.0), (10.0, 0.0)]
        self.assertGreater(max(p[1] for poly in an.pixel_outline(down, 1)
                               for p in poly), H)
        self.assertEqual(max(p[1] for poly in an.pixel_outline(down, 1, W, H)
                             for p in poly), float(H))


class BoxJudge(unittest.TestCase):
    """B6: a second detector reviews the bbox boxes.

    Measured on segtest, yolo11n proposing and yolo11s judging: 4 of 40
    boxes unconfirmed, and all 4 needed fixing (an SUV called bus, a bus roof
    called car, a "bus" over an empty median, a pedestrian boxed head to
    waist). Confidence could not find them. Nothing is deleted by default.
    The two detectors changed places on 2026-11-22; WhoProposes has why.
    """

    def test_a_box_every_judge_holds_is_confirmed(self):
        self.assertEqual(an.box_score(1.0), an.SCORE_CONFIRMED)

    def test_exactly_half_the_judges_still_confirms(self):
        self.assertEqual(an.box_score(0.5), an.SCORE_CONFIRMED)

    def test_a_box_no_judge_holds_lands_in_review(self):
        self.assertEqual(an.box_score(0.0), an.SCORE_REVIEW)
        self.assertLess(an.box_score(0.0), 0.5)    # the documented filter

    @staticmethod
    def _ns(**kw):
        import types
        base = dict(job=None, images=None, push=False, clear=False, stats=False,
                    dry_run=False, model=None, classes=None, ensemble=None,
                    task="bbox")
        base.update(kw)
        return types.SimpleNamespace(**base)

    SPEC = {"default_model": "owner/bdd-model", "judges": ["yolo11s.pt"]}

    def test_bbox_runs_its_registry_judge_by_default(self):
        a = an.resolve_options(self._ns(model="yolo11n.pt"), self.SPEC)
        self.assertEqual(a.ensemble, ["yolo11s.pt"])

    def test_a_judge_that_is_the_primary_model_is_left_out(self):
        a = an.resolve_options(self._ns(model="weights/yolo11s.pt"), self.SPEC)
        self.assertEqual(a.ensemble, [])

    def test_an_empty_ensemble_switches_the_judge_off(self):
        a = an.resolve_options(self._ns(model="yolo11n.pt", ensemble=""), self.SPEC)
        self.assertEqual(a.ensemble, [])

    def test_an_explicit_ensemble_wins(self):
        a = an.resolve_options(self._ns(model="yolo11n.pt", ensemble="a.pt,b.pt"),
                               self.SPEC)
        self.assertEqual(a.ensemble, ["a.pt", "b.pt"])

    def test_seg_keeps_its_judges_opt_in(self):
        spec = {"default_model": "m2f", "judges": ["segformer"]}
        a = an.resolve_options(self._ns(task="seg"), spec)
        self.assertEqual(a.ensemble, [])

    def _run(self, ensemble, min_agreement=0.0):
        import contextlib
        import io
        import sys
        import types
        from unittest import mock

        names = {"primary.pt": {0: "car", 1: "bus", 2: "rider"},
                 "judge.pt": {0: "car", 1: "bus"}}
        found = {"primary.pt": [(0, [10, 10, 50, 40]),      # car, judge agrees
                                (1, [60, 10, 120, 60]),     # bus, judge has none
                                (2, [130, 20, 150, 90])],   # rider, judge can't say
                 "judge.pt": [(0, [11, 11, 51, 41])]}

        class Box:
            def __init__(self, cls, xyxy):
                self.cls, self.xyxy, self.conf = cls, [xyxy], 0.9

        class Yolo:
            def __init__(self, weights):
                self.weights = weights
                self.names = names[weights]

            def predict(self, img, conf=0.25, verbose=False):
                return [types.SimpleNamespace(
                    boxes=[Box(c, b) for c, b in found[self.weights]])]

        ul = types.ModuleType("ultralytics")
        ul.YOLO = Yolo
        a = types.SimpleNamespace(model="primary.pt", trust_weights=False,
                                  ensemble=ensemble, wanted=None, conf=0.25,
                                  iou_match=0.5, min_agreement=min_agreement)
        frames = [{"index": 0, "name": "stub.png", "width": 160, "height": 100,
                   "load": lambda: np.zeros((100, 160, 3), np.uint8)}]
        label_map = {"car": 1, "bus": 2, "rider": 3}
        err = io.StringIO()
        with mock.patch.dict(sys.modules, {"ultralytics": ul}), \
                mock.patch.object(an, "resolve_weights", lambda w, t: w), \
                contextlib.redirect_stderr(err):
            shapes, _ = an.adapter_bbox(frames, label_map, a)
        by = {s["label_id"]: s for s in shapes}
        return by, err.getvalue()

    def test_the_judge_writes_a_score_on_every_box_it_can_name(self):
        by, err = self._run(["judge.pt"])
        self.assertEqual(by[1]["score"], an.SCORE_CONFIRMED)    # car
        self.assertEqual(by[2]["score"], an.SCORE_REVIEW)       # bus
        self.assertIn("1 left for review", err)

    def test_a_class_no_judge_can_name_gets_no_score_and_is_kept(self):
        by, err = self._run(["judge.pt"])
        self.assertIn(3, by)                                    # rider kept
        self.assertNotIn("score", by[3])
        self.assertIn("1 of a class no judge can name", err)

    def test_min_agreement_still_drops_but_never_an_unnameable_class(self):
        by, _ = self._run(["judge.pt"], min_agreement=0.5)
        self.assertEqual(sorted(by), [1, 3])                    # bus dropped

    def test_without_a_judge_no_box_claims_a_score(self):
        by, err = self._run([])
        self.assertEqual(len(by), 3)
        self.assertFalse(any("score" in s for s in by.values()))
        self.assertIn("no judge detector", err)


class PoseHiddenJoints(unittest.TestCase):
    """B15: pose writes only the joints the model saw.

    A points shape cannot say that one of its points is hidden, and the model
    writes a plausible coordinate for a joint it cannot see. On every fixture
    with people (yolo11x-pose, each joint labelled by eye) 84 of 323 points
    marked joints that are not in the picture: knees below a portrait's frame
    placed on the jacket, the faces of people walking away, every joint of a
    raised fist taken for a person. The skeleton task's rule, --kp-conf 0.5
    and --min-joints 5, removes all 84 and costs 2 of the 6 hidden joints a
    person could still place (two hips at 0.41 and 0.48).
    """

    HIGH, LOW = 0.9, 0.1
    HIDDEN = (0, 13, 14, 15, 16)          # nose, knees, ankles

    def _person(self, hidden=HIDDEN, low=LOW):
        xy = np.array([[100.0 + 10 * j, 50.0 + 5 * j] for j in range(17)], np.float32)
        conf = np.array([low if j in hidden else self.HIGH for j in range(17)],
                        np.float32)
        return xy, conf

    def _yolo(self, people):
        import types
        xy = np.stack([p[0] for p in people])
        cf = np.stack([p[1] for p in people])

        class Yolo:
            def __init__(self, weights):
                self.weights = weights

            def predict(self, img, conf=0.25, verbose=False):
                return [types.SimpleNamespace(
                    keypoints=types.SimpleNamespace(xy=xy, conf=cf))]
        mod = types.ModuleType("ultralytics")
        mod.YOLO = Yolo
        return mod

    def _run(self, task, people, kp_conf=0.5, min_joints=5, ensemble=(),
             hidden="outside"):
        import contextlib
        import io
        import sys
        import types
        from unittest import mock
        a = types.SimpleNamespace(model="pose.pt", trust_weights=False,
                                  ensemble=list(ensemble), point_label="person",
                                  skeleton_label="person", conf=0.25, kp_tol=0.25,
                                  min_agreement=0.0, kp_conf=kp_conf,
                                  min_joints=min_joints, hidden=hidden)
        frames = [{"index": 0, "name": "stub.png", "width": 400, "height": 300,
                   "load": lambda: np.zeros((300, 400, 3), np.uint8)}]
        err = io.StringIO()
        with mock.patch.dict(sys.modules, {"ultralytics": self._yolo(people)}), \
                mock.patch.object(an, "resolve_weights", lambda w, t: w), \
                contextlib.redirect_stderr(err):
            shapes, _ = an.ADAPTERS[task](frames, {"person": 7}, a)
        return shapes, err.getvalue()

    def test_a_joint_below_kp_conf_is_left_out_and_order_is_kept(self):
        xy, _ = self._person()
        shapes, _ = self._run("pose", [self._person()])
        self.assertEqual(len(shapes), 1)
        want = [float(v) for j in range(17) if j not in self.HIDDEN for v in xy[j]]
        self.assertEqual(shapes[0]["points"], want)

    def test_a_figure_with_too_few_joints_seen_is_dropped(self):
        # The raised fist: one joint above 0.5, sixteen below.
        fist = self._person(hidden=tuple(range(16)))
        shapes, err = self._run("pose", [fist, self._person()])
        self.assertEqual(len(shapes), 1)
        self.assertEqual(len(shapes[0]["points"]), 2 * 12)
        self.assertIn("1 figure(s) had fewer than 5 joints", err)

    def test_kp_conf_zero_and_min_joints_zero_keep_every_joint(self):
        shapes, _ = self._run("pose", [self._person()], kp_conf=0.0, min_joints=0)
        self.assertEqual(len(shapes[0]["points"]), 2 * 17)

    def test_never_an_empty_points_shape(self):
        nobody = self._person(hidden=tuple(range(17)))
        shapes, _ = self._run("pose", [nobody], min_joints=0)
        self.assertEqual(shapes, [])

    def test_the_run_reports_how_many_joints_it_left_out(self):
        _, err = self._run("pose", [self._person()])
        self.assertIn("5 hidden joint(s) left out of 1 figure(s)", err)

    def test_pose_and_skeleton_agree_on_which_joints_a_person_has(self):
        people = [self._person(), self._person(hidden=(3, 4, 9, 10, 11, 12))]
        pose, _ = self._run("pose", people)
        skel, _ = self._run("skeleton", people)
        self.assertEqual([len(s["points"]) // 2 for s in pose],
                         [sum(not e["outside"] for e in s["elements"]) for s in skel])

    def test_hidden_occluded_flags_the_joint_instead_of_dropping_it(self):
        # The course guideline wants a joint that is hidden but still
        # placeable recorded as COCO v=1 (occluded), which carries the
        # estimated position, rather than v=0 (outside, not labelled). So the
        # coordinates must be identical under both policies.
        out = self._run("skeleton", [self._person()])[0][0]["elements"]
        occ = self._run("skeleton", [self._person()],
                        hidden="occluded")[0][0]["elements"]
        low = sorted(self.HIDDEN)
        self.assertEqual([j for j, e in enumerate(out) if e["outside"]], low)
        self.assertEqual([j for j, e in enumerate(out) if e["occluded"]], [])
        self.assertEqual([j for j, e in enumerate(occ) if e["occluded"]], low)
        self.assertEqual([j for j, e in enumerate(occ) if e["outside"]], [])
        self.assertEqual([e["points"] for e in out], [e["points"] for e in occ])

    def test_a_joint_outside_the_picture_is_outside_under_either_policy(self):
        # And is not dragged to the edge, which the guideline forbids.
        xy, conf = self._person()
        xy = np.array(xy, np.float32).copy()
        xy[0] = (5000.0, 5000.0)
        for policy in ("outside", "occluded"):
            el = self._run("skeleton", [(xy, conf)],
                           hidden=policy)[0][0]["elements"]
            self.assertTrue(el[0]["outside"], policy)
            self.assertFalse(el[0]["occluded"], policy)
            self.assertEqual(el[0]["points"], [5000.0, 5000.0], policy)

    def test_judges_still_compare_all_17_joints(self):
        # judge_skeleton pairs joints by position, so it must get the full
        # set; filtering first would make every judged person disagree.
        from unittest import mock
        lengths = []
        real = an.judge_skeleton

        def spy(pts, judge_sets, tol):
            lengths.append(len(pts))
            return real(pts, judge_sets, tol)
        with mock.patch.object(an, "judge_skeleton", spy):
            shapes, _ = self._run("pose", [self._person()], ensemble=["judge.pt"])
        self.assertEqual(lengths, [17])
        self.assertEqual(len(shapes), 1)

    def test_seen_rule_boundaries(self):
        xy = [(10.0, 20.0), (0.0, 0.0), (5.0, 5.0)]
        self.assertEqual(an.joints_seen(xy, [0.5, 1.0, 0.49], 0.5), [True, False, False])
        self.assertEqual(an.joints_seen(xy, None, 0.5), [True, False, True])

    def test_default_keeps_a_figure_seen_in_part_and_drops_a_fist(self):
        # B18: on COCO, every figure with 3-4 joints seen was a real person
        # seen in part (a back view, legs below a curtain); the fist has 1.
        part = self._person(hidden=tuple(j for j in range(17) if j not in (2, 4, 6)))
        fist = self._person(hidden=tuple(range(16)))
        shapes, _ = self._run("pose", [part, fist], min_joints=an.DEFAULT_MIN_JOINTS)
        self.assertEqual([len(s["points"]) // 2 for s in shapes], [3])

    def test_one_min_joints_default_everywhere(self):
        import demo
        import os
        self.assertEqual(an.DEFAULT_MIN_JOINTS, 3)
        self.assertEqual(demo.Args("pose", "m").min_joints, an.DEFAULT_MIN_JOINTS)
        here = os.path.dirname(os.path.abspath(an.__file__))
        with open(os.path.join(here, "localcheck.py"), encoding="utf-8") as fh:
            self.assertIn("default=an.DEFAULT_MIN_JOINTS", fh.read())
        with open(os.path.join(here, "annotate.py"), encoding="utf-8") as fh:
            self.assertIn('"--min-joints", type=int, default=DEFAULT_MIN_JOINTS', fh.read())


class HandSecondPass(unittest.TestCase):
    """B16: hands MediaPipe's default misses, added and flagged, never swapped.

    Measured: the default 0.5 found 2 of the 5 visible hands on the fixtures.
    A pass at 0.3 finds 4, and on 140 COCO photos its extra hands were 16
    right of 18 once the 2 duplicates (IoU 0.64 and 0.53 with a hand already
    found) were dropped. So the default pass is kept exactly, the low pass
    may only add a hand nothing overlaps, and an added hand is scored 0.4.
    """

    W, H = 400, 300

    @staticmethod
    def _hand(x0, y0, size=40.0, W=400, H=300):
        import types
        return [types.SimpleNamespace(x=(x0 + size * (j % 5) / 4.0) / W,
                                      y=(y0 + size * (j // 5) / 4.0) / H)
                for j in range(21)]

    def _run(self, kind="hand", hand_conf=0.3):
        import contextlib
        import io
        import types
        from unittest import mock
        A = self._hand(50, 50)
        A_again = self._hand(54, 52)             # IoU about 0.75 with A
        B = self._hand(250, 150)                 # a hand only the low pass finds
        B_again = self._hand(253, 153)           # ...found twice by that pass
        calls = []

        class Det:
            def __init__(self, conf):
                self.conf = conf

            def detect(self, image):
                found = [A] if self.conf is None else [A, A_again, B, B_again]
                key = "hand_landmarks" if kind == "hand" else "face_landmarks"
                return types.SimpleNamespace(**{key: found})

        mp = types.SimpleNamespace(Image=lambda image_format, data: data,
                                   ImageFormat=types.SimpleNamespace(SRGB=1))

        def fake(k, limit, min_conf=None):
            calls.append((k, min_conf))
            return mp, Det(min_conf)
        a = types.SimpleNamespace(max_subjects=10, point_label=None, hand_conf=hand_conf)
        frames = [{"index": 0, "name": "stub.png", "width": self.W, "height": self.H,
                   "load": lambda: np.zeros((self.H, self.W, 3), np.uint8)}]
        err = io.StringIO()
        attr = "hand_landmarks" if kind == "hand" else "face_landmarks"
        with mock.patch.object(an, "_mp_landmarker", fake), \
                contextlib.redirect_stderr(err):
            shapes, _ = an._mp_adapter(kind, frames, {kind: 3}, a, kind, attr)
        return shapes, calls, err.getvalue()

    def test_default_hands_unchanged_extra_hand_flagged_duplicate_dropped(self):
        shapes, calls, err = self._run()
        self.assertEqual(len(shapes), 2)
        self.assertNotIn("score", shapes[0])                   # A, as before
        self.assertEqual(shapes[1]["score"], an.SCORE_REVIEW)  # B, added
        self.assertAlmostEqual(shapes[1]["points"][0], 250.0, places=3)
        self.assertEqual(calls, [("hand", None), ("hand", 0.3)])
        self.assertIn("1 hand(s) found only below MediaPipe's default", err)

    def test_hand_conf_at_the_default_runs_one_pass(self):
        shapes, calls, err = self._run(hand_conf=0.5)
        self.assertEqual(calls, [("hand", None)])
        self.assertEqual(len(shapes), 1)
        self.assertNotIn("found only below", err)

    def test_face_never_gets_a_second_pass(self):
        shapes, calls, _ = self._run(kind="face")
        self.assertEqual(calls, [("face", None)])
        self.assertFalse(any("score" in s for s in shapes))

    def test_the_landmarker_receives_the_confidence(self):
        import sys
        import types
        from unittest import mock
        seen = []
        vision = types.ModuleType("mediapipe.tasks.python.vision")

        def options(**kw):
            seen.append(kw)
            return kw
        vision.HandLandmarkerOptions = options
        vision.FaceLandmarkerOptions = options
        vision.HandLandmarker = types.SimpleNamespace(create_from_options=lambda o: o)
        vision.FaceLandmarker = types.SimpleNamespace(create_from_options=lambda o: o)
        mp_python = types.ModuleType("mediapipe.tasks.python")
        mp_python.BaseOptions = lambda model_asset_path: model_asset_path
        mp_python.vision = vision
        tasks = types.ModuleType("mediapipe.tasks")
        tasks.python = mp_python
        mp = types.ModuleType("mediapipe")
        mp.tasks = tasks
        mods = {"mediapipe": mp, "mediapipe.tasks": tasks,
                "mediapipe.tasks.python": mp_python,
                "mediapipe.tasks.python.vision": vision}
        with mock.patch.dict(sys.modules, mods), \
                mock.patch.object(an, "ensure_mediapipe_model", lambda k: k + ".task"):
            an._mp_landmarker("hand", 10, 0.3)
            an._mp_landmarker("hand", 10)
            an._mp_landmarker("face", 10)
        self.assertEqual(seen[0]["min_hand_detection_confidence"], 0.3)
        self.assertEqual(seen[0]["min_hand_presence_confidence"], 0.3)
        self.assertNotIn("min_hand_detection_confidence", seen[1])
        self.assertNotIn("min_hand_detection_confidence", seen[2])

    def test_one_hand_conf_default_everywhere(self):
        import demo
        import os
        self.assertEqual(an.DEFAULT_HAND_CONF, 0.3)
        self.assertEqual(an.MEDIAPIPE_DEFAULT_CONF, 0.5)
        self.assertEqual(demo.Args("hand", "m").hand_conf, an.DEFAULT_HAND_CONF)
        here = os.path.dirname(os.path.abspath(an.__file__))
        with open(os.path.join(here, "localcheck.py"), encoding="utf-8") as fh:
            self.assertIn("default=an.DEFAULT_HAND_CONF", fh.read())
        with open(os.path.join(here, "annotate.py"), encoding="utf-8") as fh:
            self.assertIn('"--hand-conf", type=float, default=DEFAULT_HAND_CONF', fh.read())

    def test_landmark_box(self):
        self.assertEqual(an.landmark_box([(3, 9), (1, 4), (7, 2)]), (1, 2, 7, 9))


class CuboidCorroboration(unittest.TestCase):
    """B21: cuboids get the detector check seg uses.

    Measured on 27 cuboids over 7 dashcam frames, each looked at: the 15 a
    same-class yolo11s box covered were all real; the 12 it did not included
    all three clear errors (a hedge called car, a snowy kerb, a bus called
    car). Uncovered cuboids are kept and scored 0.4, not deleted.
    """

    A = [(100, 100), (140, 100), (140, 130), (100, 130)] * 2     # a car, covered
    B = [(300, 100), (340, 100), (340, 130), (300, 130)] * 2     # the hedge
    P = [(200, 60), (212, 60), (212, 120), (200, 120)] * 2       # a pedestrian

    def _run(self, check=("car", "person"), strict=()):
        import contextlib
        import io
        import sys
        import types
        from unittest import mock
        built = []

        class Box:
            def __init__(self, cls, xyxy):
                self.cls, self.xyxy = cls, [xyxy]

        class Yolo:
            names = {0: "car", 1: "person"}

            def __init__(self, weights):
                built.append(weights)

            def predict(self, img, conf=0.25, verbose=False):
                return [types.SimpleNamespace(boxes=[Box(0, [98, 98, 142, 132]),
                                                     Box(1, [198, 58, 214, 122])])]
        ul = types.ModuleType("ultralytics")
        ul.YOLO = Yolo
        dets = [{"score": 0.9, "name": n, "xyz": pts, "whl": None, "theta": 0.0}
                for n, pts in (("car", self.A), ("car", self.B), ("pedestrian", self.P))]
        a = types.SimpleNamespace(model="m.onnx", hfov=81.0, ignore_bottom=0.0, conf=0.25,
                                  wanted=None, corroborate_classes=list(check),
                                  strict_classes=list(strict),
                                  corroborate_model="yolo11s.pt", corroborate_conf=0.05,
                                  trust_weights=False)
        frames = [{"index": 0, "name": "stub.png", "width": 400, "height": 300,
                   "load": lambda: np.zeros((300, 400, 3), np.uint8)}]
        err = io.StringIO()
        with mock.patch.dict(sys.modules, {"ultralytics": ul}), \
                mock.patch.object(an, "mono3d_session", lambda p: (None, 576, 768)), \
                mock.patch.object(an, "mono3d_detect", lambda *x: (dets, None)), \
                mock.patch.object(an, "cuboid_corners", lambda xyz, whl, th, P: list(xyz)), \
                mock.patch.object(an, "resolve_weights", lambda w, t: w), \
                contextlib.redirect_stderr(err):
            shapes, _ = an.adapter_cuboid(frames, {"car": 1, "pedestrian": 2}, a)
        return shapes, built, err.getvalue()

    def test_covered_confirmed_uncovered_flagged_pedestrian_checked_as_person(self):
        shapes, built, err = self._run()
        self.assertEqual([s.get("score") for s in shapes],
                         [an.SCORE_CONFIRMED, an.SCORE_REVIEW, an.SCORE_CONFIRMED])
        self.assertEqual(built, ["yolo11s.pt"])
        self.assertIn("1 of 3 cuboid(s) no yolo11s.pt box covers", err)

    def test_strict_drops_the_uncovered_cuboid(self):
        shapes, _, err = self._run(strict=("car",))
        self.assertEqual(len(shapes), 2)
        self.assertIn("1 dropped as strict", err)

    def test_switched_off_builds_no_detector_and_writes_no_score(self):
        shapes, built, _ = self._run(check=())
        self.assertEqual(built, [])
        self.assertEqual(len(shapes), 3)
        self.assertFalse(any("score" in s for s in shapes))

    def test_cuboid_box_is_clipped_to_the_frame(self):
        pts = [(-20, 10), (50, -5), (420, 200), (30, 330)]
        self.assertEqual(an.cuboid_box(pts, 400, 300), (0, 0, 399, 299))


class ModelPathsFromAnotherFolder(unittest.TestCase):
    """B20: run from any other folder, model files beside the script are used.

    Measured: from another folder a bare 'yolo11x-pose.pt' was not found, and
    ultralytics would have downloaded 118 MB from GitHub into that folder
    although the file sits beside annotate.py; the cuboid model failed with
    "no such model file". A file in the working folder must still win.
    """

    def setUp(self):
        import os
        import tempfile
        self.cwd = os.getcwd()
        self.tool = tempfile.mkdtemp()
        self.work = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.tool, "models"))
        for rel in ("w.pt", os.path.join("models", "m.onnx")):
            with open(os.path.join(self.tool, rel), "wb") as fh:
                fh.write(b"x")
        self.old_here = an.HERE
        an.HERE = self.tool
        os.chdir(self.work)

    def tearDown(self):
        import os
        import shutil
        os.chdir(self.cwd)
        an.HERE = self.old_here
        shutil.rmtree(self.tool, ignore_errors=True)
        shutil.rmtree(self.work, ignore_errors=True)

    def test_a_bare_weights_name_resolves_beside_the_script(self):
        import os
        self.assertEqual(an.resolve_weights("w.pt"), os.path.join(self.tool, "w.pt"))

    def test_a_file_in_the_working_folder_still_wins(self):
        with open("w.pt", "wb") as fh:
            fh.write(b"y")
        self.assertEqual(an.resolve_weights("w.pt"), "w.pt")

    def test_a_name_found_nowhere_is_left_as_it_was(self):
        self.assertEqual(an.resolve_weights("other.pt"), "other.pt")

    def test_a_repo_id_is_not_rewritten(self):
        self.assertEqual(an.beside_script("owner/name"), "owner/name")

    def test_the_cuboid_model_resolves_beside_the_script(self):
        import os
        import sys
        import types
        from unittest import mock
        opened = []

        class Session:
            def __init__(self, path, providers=None):
                opened.append(path)

            def get_inputs(self):
                return [types.SimpleNamespace(name="image", shape=[1, 3, 576, 768]),
                        types.SimpleNamespace(name="P2", shape=[1, 3, 4])]
        ort = types.ModuleType("onnxruntime")
        ort.InferenceSession = Session
        with mock.patch.dict(sys.modules, {"onnxruntime": ort}):
            _, h, w = an.mono3d_session(os.path.join("models", "m.onnx"))
        self.assertEqual(opened, [os.path.join(self.tool, "models", "m.onnx")])
        self.assertEqual((h, w), (576, 768))


class TrackGuard(unittest.TestCase):
    """Frame paths say whether a job is bbox or seg; a mismatch is refused."""

    @staticmethod
    def _frames(name):
        return [{"index": 0, "name": name}]

    def test_the_track_is_read_from_the_frame_path(self):
        self.assertEqual(an.frames_track(self._frames("week1-bbox/0001.jpg")), "bbox")
        self.assertEqual(an.frames_track(self._frames("week1-seg/0001.jpg")), "seg")
        self.assertIsNone(an.frames_track(self._frames("frame.png")))
        self.assertIsNone(an.frames_track([]))

    def test_a_mismatch_is_refused(self):
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as e:
                an.check_track(self._frames("week1-bbox/0001.jpg"), {"track": "seg"}, "seg", False)
        self.assertEqual(e.exception.code, 2)

    def test_force_track_really_overrides(self):
        # The refusal told people to pass --force-track and the flag was ignored.
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            an.check_track(self._frames("week1-bbox/0001.jpg"), {"track": "seg"}, "seg", True)
        self.assertIn("going ahead because --force-track", err.getvalue())


class GuidedMode(unittest.TestCase):
    """The guide asks, then runs annotate.main with the flags it built."""

    LABELS = ([{"name": n, "type": "any"} for n in ("road", "car", "person", "pole")] +
              [{"name": "lane/single white", "type": "polyline"},
               {"name": "body", "type": "skeleton"}])

    def _run(self, answers, frame="week1-seg/000001.jpg", labels=None, nframes=4,
             cli_code=0, busy=(), start=None):
        import os
        from unittest import mock
        import guide
        feed = iter(answers)
        said, calls, envs = [], [], []

        def ask(prompt):
            try:
                return next(feed)
            except StopIteration:
                raise EOFError       # what input() raises when input runs out

        def cli(argv):
            calls.append(list(argv))
            envs.append(os.environ.get("CVAT_TOKEN"))
            if isinstance(cli_code, BaseException):
                raise cli_code
            return cli_code
        frames = [{"index": i, "name": frame, "width": 10, "height": 10} for i in range(nframes)]
        if start is not None:
            for f in frames:
                f["number"] = start + f["index"]
        with mock.patch.dict(os.environ, {}), \
                mock.patch.object(guide.ck, "token_for", lambda h, u: "tok123"), \
                mock.patch.object(guide.ck, "label_info",
                                  lambda h, t, j: self.LABELS if labels is None else labels), \
                mock.patch.object(guide.ck, "fetch_frames", lambda h, t, j: frames), \
                mock.patch.object(guide.ck, "annotated_frames", lambda h, t, j: set(busy)):
            os.environ.pop("CVAT_TOKEN", None)
            code = guide.run(cli, ask=ask, out=said.append)
        return code, calls, "\n".join(said), envs

    def test_course_server_previews_in_a_window_and_never_writes_pictures(self):
        import guide
        code, calls, said, envs = self._run(["2", "alice", "42", "1", "", "", "y", "n"])
        self.assertEqual(code, 0)
        base = ["--task", "seg", "--job", "42", "--host", guide.COURSE, "--user", "alice"]
        self.assertEqual(calls[0], base + ["--dry-run", "--stats", "--limit", "3", "--show"])
        self.assertNotIn("--preview", calls[0])
        self.assertEqual(calls[1], base + ["--push", "--stats"])
        self.assertEqual(envs, ["tok123", "tok123"])       # one login, reused
        self.assertIn(guide.command_line(calls[1]), said)

    def test_local_cvat_writes_preview_pictures_and_pushes_only_on_yes(self):
        import guide
        code, calls, said, _ = self._run(["1", "", "7", "1", "2", "n", ""])
        self.assertEqual(len(calls), 1)                     # no push without a yes
        self.assertIn("--preview", calls[0])
        self.assertTrue(calls[0][calls[0].index("--preview") + 1].endswith("job7_seg"))
        self.assertEqual(calls[0][calls[0].index("--limit") + 1], "2")
        self.assertIn("Nothing was pushed", said)
        self.assertIn("--push", said.splitlines()[-1])

    def test_tasks_the_job_cannot_take_are_named_with_the_reason(self):
        _, _, said, _ = self._run(["2", "alice", "42", "1", "", "n", "n"])
        offered = said.split("What should the tool annotate?")[1].split("choose")[0]
        self.assertNotIn("bbox", offered)
        self.assertIn("seg-track and bbox is a bbox task", said)

    def test_frames_with_reference_shapes_are_left_alone_by_default(self):
        # Course jobs carry reference shapes; preview and push must both skip them.
        code, calls, said, _ = self._run(["2", "alice", "42", "", "1", "", "", "y", "n"],
                                         busy={0, 1})
        self.assertEqual(code, 0)
        self.assertIn("2 of 4 frames already hold shapes", said)
        self.assertIn("--skip-annotated", calls[0])
        self.assertIn("--skip-annotated", calls[1])
        self.assertIn("The 2 frame(s) that already hold shapes are left alone", said)
        self.assertEqual(calls[0][calls[0].index("--limit") + 1], "2")   # min(3, 2 left)

    def test_reference_frames_are_found_on_a_job_that_starts_at_frame_30(self):
        # Job 1819 on the course server: frames 30-59, reference work on 31-56.
        # Counting from 0 hid every one of them.
        code, calls, said, _ = self._run(["2", "alice", "42", "", "1", "", "", "y", "n"],
                                         busy={31, 99}, start=30)
        self.assertIn("1 of 4 frames already hold shapes", said)
        self.assertIn("--skip-annotated", calls[0])

    def test_writing_over_them_is_possible_but_must_be_chosen(self):
        _, calls, _, _ = self._run(["2", "alice", "42", "n", "1", "", "", "n", ""],
                                   busy={0, 1})
        self.assertNotIn("--skip-annotated", calls[0])

    def test_a_fully_annotated_job_stops_before_running_anything(self):
        code, calls, said, _ = self._run(["2", "alice", "42", ""], busy={0, 1, 2, 3})
        self.assertEqual((code, calls), (0, []))
        self.assertIn("nothing left to pre-annotate", said)

    def test_body_pose_is_not_offered_for_face_region_skeletons(self):
        # Job 1819: seven face-region skeleton labels; offering body pose
        # there would only fail after the model had run.
        import guide
        face = [{"name": "eye_l", "type": "skeleton", "sublabels": [{"name": "1"}] * 6}]
        ok, why = guide.fit("skeleton", {"track": None}, face, None)
        self.assertFalse(ok)
        self.assertIn("17-joint body skeleton", why)

    def test_body_pose_is_offered_for_a_17_joint_skeleton(self):
        import guide
        body = [{"name": "person_vf17", "type": "skeleton",
                 "sublabels": [{"name": n} for n in an.COCO17]},
                {"name": "eye_l", "type": "skeleton", "sublabels": [{"name": "1"}] * 6}]
        ok, _ = guide.fit("skeleton", {"track": None}, body, None)
        self.assertTrue(ok)
        self.assertEqual([l["name"] for l in guide.body_skeletons(body)], ["person_vf17"])

    def test_labels_without_a_type_count_as_any(self):
        # Older CVAT versions return label records with no "type" field.
        import guide
        ok, _ = guide.fit("seg", {"track": "seg"}, [{"name": "road"}, {"name": "car"}], None)
        self.assertTrue(ok)
        ok, _ = guide.fit("pose", {"track": None}, [{"name": "person"}], None)
        self.assertTrue(ok)

    def test_a_job_no_task_fits_stops_before_running_anything(self):
        code, calls, said, _ = self._run(["1", "", "7"], labels=[], frame="frame.png")
        self.assertEqual((code, calls), (1, []))
        self.assertIn("No task can write into this job's labels", said)

    def test_lane_asks_for_the_class_and_bbox_defaults_to_yolo11s(self):
        lab = [{"name": "lane/single white", "type": "polyline"}, {"name": "car", "type": "any"}]
        # bbox-track job: bbox, pose, face, lane, ... so lane is item 4.
        _, calls, _, _ = self._run(["1", "", "7", "4", "1", "", "n", ""],
                                   labels=lab, frame="week1-bbox/1.jpg")
        self.assertEqual(calls[0][:2], ["--task", "lane"])
        self.assertIn("--lane-label", calls[0])
        self.assertEqual(calls[0][calls[0].index("--lane-label") + 1], "lane/single white")
        _, calls, _, _ = self._run(["1", "", "7", "1", "", "", "n", ""],
                                   labels=lab, frame="week1-bbox/1.jpg")
        self.assertEqual(calls[0][:2], ["--task", "bbox"])
        self.assertEqual(calls[0][calls[0].index("--model") + 1], "yolo11s.pt")

    def test_pose_points_label_defaults_to_person(self):
        _, calls, _, _ = self._run(["1", "", "7", "2", "", "", "n", ""])
        self.assertEqual(calls[0][:2], ["--task", "pose"])
        self.assertEqual(calls[0][calls[0].index("--point-label") + 1], "person")

    def test_a_failed_preview_stops_before_the_push_question(self):
        code, calls, said, _ = self._run(["1", "", "7", "1", "", "n"], cli_code=SystemExit(2))
        self.assertEqual((code, len(calls)), (2, 1))
        self.assertIn("Nothing was written to CVAT", said)

    def test_end_of_input_stops_cleanly(self):
        code, calls, said, _ = self._run(["1"])
        self.assertEqual((code, calls), (1, []))
        self.assertIn("Stopped", said)

    def test_offline_folder_previews_and_has_nothing_to_push(self):
        import os
        import shutil
        import tempfile
        import cv2
        d = tempfile.mkdtemp()
        try:
            cv2.imwrite(os.path.join(d, "f.png"), np.zeros((12, 16, 3), np.uint8))
            code, calls, said, _ = self._run(["3", d, "1", "", "n"])
        finally:
            shutil.rmtree(d, ignore_errors=True)
        self.assertEqual(code, 0)
        self.assertEqual(calls[0][:4], ["--task", "seg", "--images", d])
        self.assertIn("--preview", calls[0])
        self.assertIn("offline run", said)
        # The repeat command must be one the CLI accepts: it needs an action.
        import argparse
        repeat = said.splitlines()[-1].split("annotate.py ", 1)[1]
        self.assertIn("--preview", repeat)
        self.assertNotIn("--limit", repeat)
        ns = argparse.Namespace(job=None, images=d, push=False, clear=False, stats="--stats" in repeat,
                                dry_run=False, preview="--preview" in repeat, show=False)
        self.assertEqual(an.run_problems(ns), [])

    def test_the_printed_command_quotes_what_needs_it(self):
        import guide
        self.assertEqual(guide.command_line(["--lane-label", "lane/single white"]),
                         'python annotate.py --lane-label "lane/single white"')

    def test_every_registry_task_has_a_rule_and_no_rule_is_stale(self):
        import guide
        self.assertEqual(set(guide.NEEDS), set(an.load_registry()))

    def test_no_arguments_and_guide_flag_both_start_the_guide(self):
        from unittest import mock
        import guide
        seen = []
        with mock.patch.object(guide, "run", lambda cli: seen.append(cli) or 0):
            an.main([])
            an.main(["--guide"])
        self.assertEqual(seen, [an.main, an.main])


class PreviewAndDataRule(unittest.TestCase):
    """--preview writes pictures, --show only displays, and a remote host's
    frames are never written to this machine."""

    def test_preview_pictures_from_a_remote_host_are_refused(self):
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                ck.enforce_data_policy("https://cvat.edufun.ai", None, None, False,
                                       preview="pv")
        ck.enforce_data_policy("http://localhost:8080", None, None, False, preview="pv")
        ck.enforce_data_policy("https://cvat.edufun.ai", None, None, True, preview="pv")

    def test_main_refuses_remote_preview_pictures_before_logging_in(self):
        import contextlib
        import io
        from unittest import mock

        def no_login(*a, **k):
            raise AssertionError("asked for a login before refusing")
        with mock.patch.object(an.ck, "token_for", no_login), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as e:
                an.main(["--task", "seg", "--job", "1", "--host", "https://cvat.edufun.ai",
                         "--preview", "pv"])
        self.assertEqual(e.exception.code, 2)
        self.assertIn("--preview would write pictures", err.getvalue())

    def test_preview_file_names_are_safe(self):
        self.assertEqual(an.preview_name({"index": 3, "name": "week1-seg/a b:c.jpg"}),
                         "003_a_b_c.png")

    def test_pictures_name_shapes_with_the_job_labels(self):
        from unittest import mock
        import demo
        seen = []
        frame = {"index": 0, "load": lambda: np.zeros((10, 10, 3), np.uint8)}
        shapes = [{"frame": 0, "label_id": 5, "score": 0.4, "points": [1, 1, 5, 5]},
                  {"frame": 0, "label_id": 5, "points": [1, 1, 5, 5], "_name": "car #2"}]
        with mock.patch.dict(demo.DRAW, {"rectangle": lambda img, s, n: seen.append(n)}):
            demo.render_shapes(frame, shapes, "rectangle", names={5: "lamp"})
        self.assertEqual(seen, ["lamp REVIEW", "car #2"])

    def _main_with_one_box(self, extra):
        import contextlib
        import io
        import os
        import tempfile
        import cv2
        from unittest import mock
        d = tempfile.mkdtemp()
        imgs = os.path.join(d, "imgs")
        os.makedirs(imgs)
        for n in ("a.png", "b.png"):
            cv2.imwrite(os.path.join(imgs, n), np.zeros((24, 32, 3), np.uint8))

        def fake(frames, label_map, a):
            return [ck.rectangle(label_map["car"], f["index"], 2, 2, 20, 15)
                    for f in frames], {"car": len(frames)}
        with mock.patch.dict(an.ADAPTERS, {"bbox": fake}), \
                contextlib.redirect_stderr(io.StringIO()):
            an.main(["--task", "bbox", "--images", imgs, "--model", "yolo11n.pt",
                     "--ensemble", "", "--dry-run"] + extra)
        return d

    def test_main_writes_one_picture_per_frame(self):
        import os
        import shutil
        import tempfile
        out = os.path.join(tempfile.mkdtemp(), "pv")
        d = self._main_with_one_box(["--preview", out])
        try:
            self.assertEqual(sorted(os.listdir(out)), ["000_a.png", "001_b.png"])
        finally:
            shutil.rmtree(os.path.dirname(out), ignore_errors=True)
            shutil.rmtree(d, ignore_errors=True)

    def test_show_displays_without_writing_and_esc_stops(self):
        import shutil
        from unittest import mock
        shown = []
        with mock.patch.object(an.cv2, "namedWindow", lambda *a: None), \
                mock.patch.object(an.cv2, "setWindowTitle", lambda *a: None), \
                mock.patch.object(an.cv2, "imshow", lambda name, img: shown.append(name)), \
                mock.patch.object(an.cv2, "waitKey", lambda ms: 27), \
                mock.patch.object(an.cv2, "destroyAllWindows", lambda: None):
            d = self._main_with_one_box(["--show"])
        shutil.rmtree(d, ignore_errors=True)
        self.assertEqual(shown, ["preview"])                # Esc after the first frame


class AlignSublabels(unittest.TestCase):
    """ck.align_sublabels: by name when the job uses our names, else by number.

    Course task 409 numbers its 17 sublabels 1..17 and task 480 numbers its 50
    face points 0..49, so the name lookup that used to be the only path finds
    nothing on either of them.
    """

    def test_matching_names_win_and_their_order_does_not_matter(self):
        subs = {"left_eye": 2, "nose": 1}
        self.assertEqual(ck.align_sublabels(subs, ["nose", "left_eye"]),
                         {"nose": 1, "left_eye": 2})

    def test_numbered_sublabels_are_positional_sorted_as_numbers(self):
        subs = {str(i): 100 + i for i in range(1, 18)}
        got = ck.align_sublabels(subs, an.COCO17)
        self.assertEqual(got["nose"], 101)
        self.assertEqual(got["right_ankle"], 117)
        # The trap this exists for: as text "10" sorts before "2", which puts
        # the right wrist where the left eye belongs and nothing looks wrong.
        self.assertEqual(got[an.COCO17[9]], 110)
        self.assertEqual(got[an.COCO17[1]], 102)

    def test_the_face_job_layout_maps_each_label_separately(self):
        subs = {str(i): 500 + i for i in range(14, 22)}      # mattrai, 8 points
        got = ck.align_sublabels(subs, sorted(an.FACE50["mattrai"], key=int))
        self.assertEqual(got["14"], 514)
        self.assertEqual(got["21"], 521)

    def test_a_count_mismatch_is_refused_rather_than_guessed(self):
        with self.assertRaises(ValueError):
            ck.align_sublabels({"1": 1, "2": 2}, an.COCO17)

    def test_names_that_are_neither_ours_nor_numbers_are_refused(self):
        with self.assertRaises(ValueError):
            ck.align_sublabels({"head": 1, "foot": 2}, ["nose", "left_eye"])


class FaceSkeletonTable(unittest.TestCase):
    """The measured face table, and what load_point_map refuses."""

    def test_the_table_covers_fifty_points_numbered_without_a_gap(self):
        pts = [int(p) for lab in an.FACE50.values() for p in lab]
        self.assertEqual(sorted(pts), list(range(50)))
        self.assertEqual(len(an.FACE50), 7)

    def test_every_point_maps_to_a_distinct_landmark_in_range(self):
        idx = [i for lab in an.FACE50.values() for i in lab.values()]
        self.assertEqual(len(set(idx)), 50)
        self.assertTrue(all(0 <= i < 478 for i in idx), sorted(idx)[-3:])

    def _write(self, tmp, payload):
        import json
        import os
        p = os.path.join(tmp, "map.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        return p

    def test_a_point_map_file_with_a_named_point_is_refused(self):
        # The point names ARE the numbers the job uses, so a word here means
        # the file was written against some other taxonomy.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, {"mattrai": {"inner_corner": 33}})
            with self.assertRaises(SystemExit):
                an.load_point_map(p)

    def test_a_point_map_file_is_read_through_its_mapping_key(self):
        # So the file the measurement script writes, which also carries its
        # own provenance fields, can be passed straight to --point-map.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, {"mean_px": 6.9, "mapping": {"eye": {"0": 33}}})
            self.assertEqual(an.load_point_map(p), {"eye": {"0": 33}})

    def test_a_landmark_index_that_is_not_an_index_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, {"eye": {"0": "33"}})
            with self.assertRaises(SystemExit):
                an.load_point_map(p)


class AdaptersResolveTheirGlobals(unittest.TestCase):
    """Every global name an adapter loads must exist at module level.

    adapter_tracking called job_name, which was a closure inside
    adapter_bbox. Python resolves that at RUN time, so the task raised
    NameError the moment it reached a detection, and nothing noticed: the
    tracking unit tests stub the adapter out, and the regression reported it
    as a refusal next to a count rather than as a crash. Reading the
    bytecode finds the whole class of mistake rather than this one instance.
    """

    @staticmethod
    def _global_loads(code, out=None):
        import dis
        out = set() if out is None else out
        for ins in dis.get_instructions(code):
            if ins.opname == "LOAD_GLOBAL":
                out.add(ins.argval)
        for c in code.co_consts:                     # nested defs and lambdas
            if hasattr(c, "co_consts"):
                AdaptersResolveTheirGlobals._global_loads(c, out)
        return out

    def test_every_adapter_only_loads_globals_that_exist(self):
        import builtins
        missing = {}
        for task, fn in sorted(an.ADAPTERS.items()):
            bad = sorted(n for n in self._global_loads(fn.__code__)
                         if not hasattr(an, n) and not hasattr(builtins, n))
            if bad:
                missing[task] = bad
        self.assertEqual(missing, {},
                         "an adapter names something that does not exist at "
                         "module level, which is a NameError the first time "
                         "that line runs")

    def test_the_scan_would_notice_a_name_that_is_not_there(self):
        # A check that cannot fail is not a check.
        def stand_in():
            return a_name_no_module_defines                  # noqa: F821
        self.assertIn("a_name_no_module_defines",
                      self._global_loads(stand_in.__code__))

    def test_bbox_and_tracking_agree_on_the_label_a_class_maps_to(self):
        labels = {"pedestrian": 1, "car": 2}
        self.assertEqual(an.job_label_name("person", labels), "pedestrian")
        self.assertEqual(an.job_label_name("car", labels), "car")
        # A job that spells it the COCO way keeps the COCO name.
        self.assertEqual(an.job_label_name("person", {"person": 1}), "person")
        # And a class the job has no label for comes back mapped, so the
        # caller's "not in label_map" test still rejects it.
        self.assertEqual(an.job_label_name("person", {"car": 2}), "pedestrian")


class FrameSelection(unittest.TestCase):
    """--frames, for redoing a few frames of a job and nothing else."""

    FRAMES = [{"index": i, "name": "f%02d.jpg" % i} for i in (0, 2, 13, 22, 29)]

    def test_the_job_order_is_kept_whatever_order_was_asked_for(self):
        got = an.frames_wanted(self.FRAMES, [13, 2])
        self.assertEqual([f["index"] for f in got], [2, 13])

    def test_asking_for_one_frame_gives_one_frame(self):
        self.assertEqual([f["index"] for f in an.frames_wanted(self.FRAMES, [29])],
                         [29])

    def test_a_frame_the_job_does_not_have_stops_the_run(self):
        # Running on nothing and reporting success is how a run gets believed.
        with self.assertRaises(SystemExit):
            an.frames_wanted(self.FRAMES, [2, 30])


class ClearSelection(unittest.TestCase):
    """What a clear would delete, decided away from the server.

    This is the one function in the kit whose mistakes are unrecoverable, so
    the rule lives apart from the request that sends it.
    """

    SHAPES = [
        {"frame": 0, "source": "auto"},
        {"frame": 2, "source": "file"},                      # course reference
        {"frame": 13, "source": "file"},
        {"frame": 18, "source": "auto"},
        {"frame": 29, "source": "auto"},
        {"frame": 29, "source": "manual"},                   # drawn by hand
    ]

    def test_without_frames_every_auto_shape_goes_and_nothing_else(self):
        got = ck.auto_shapes_to_clear(self.SHAPES)
        self.assertEqual([s["frame"] for s in got], [0, 18, 29])

    def test_with_frames_only_those_frames_are_touched(self):
        got = ck.auto_shapes_to_clear(self.SHAPES, [29])
        self.assertEqual(got, [{"frame": 29, "source": "auto"}])

    def test_imported_and_hand_drawn_shapes_are_never_selected(self):
        for frames in (None, [2], [13], [29], [0, 2, 13, 18, 29]):
            got = ck.auto_shapes_to_clear(self.SHAPES, frames)
            self.assertTrue(all(s["source"] == "auto" for s in got), frames)

    def test_a_frame_with_nothing_of_ours_selects_nothing(self):
        self.assertEqual(ck.auto_shapes_to_clear(self.SHAPES, [2, 13, 22]), [])


class ManualSourceAndLedger(unittest.TestCase):
    """Shapes go out as source=manual, so a sample shows no "(AUTO)" tag, and
    a local ledger of the ids the push created is what lets --clear find its
    own shapes again. The clear rule is unrecoverable when wrong, so every
    branch of it is pinned here against a fake server."""

    def skel(self, sid, frame, src, pts=(10.0, 20.0)):
        return {"id": sid, "frame": frame, "label_id": 5, "type": "skeleton",
                "points": [], "occluded": False, "outside": False,
                "rotation": 0.0, "source": src, "elements": [
                    {"id": sid * 10, "label_id": 51, "points": list(pts),
                     "occluded": False, "outside": False, "source": src},
                    {"id": sid * 10 + 1, "label_id": 52, "points": [30.0, 40.0],
                     "occluded": True, "outside": False, "source": src}]}

    def fake_server(self, shapes):
        """get/patch over an in-memory job; create assigns new ids."""
        import copy
        state = {"shapes": [copy.deepcopy(s) for s in shapes], "next": 9000, "sent": []}

        def get(host, path, token, binary=False):
            return {"shapes": copy.deepcopy(state["shapes"])}

        def patch(host, path, token, payload):
            state["sent"].append((path, copy.deepcopy(payload)))
            if "action=create" in path:
                for s in payload["shapes"]:
                    s = copy.deepcopy(s)
                    s["id"] = state["next"]
                    state["next"] += 1
                    state["shapes"].append(s)
            elif "action=delete" in path:
                gone = {s["id"] for s in payload["shapes"]}
                state["shapes"] = [s for s in state["shapes"] if s["id"] not in gone]
            return {}
        return state, get, patch

    def test_with_source_reaches_elements_and_tracked_shapes_and_copies(self):
        s = ck.skeleton(5, 0, [ck.skeleton_element(51, 0, 1, 2)])
        t = ck.track(5, ck.close_track([ck.tracked_shape(0, "rectangle", [1, 1, 4, 4])], 3))
        out = ck.with_source([s, t], "manual")
        self.assertEqual(out[0]["source"], "manual")
        self.assertEqual({e["source"] for e in out[0]["elements"]}, {"manual"})
        self.assertEqual(out[1]["source"], "manual")
        self.assertEqual(s["source"], "auto")                  # input untouched
        self.assertEqual(s["elements"][0]["source"], "auto")

    def test_fingerprint_ignores_origin_but_sees_any_edit(self):
        a = self.skel(1, 3, "auto")
        b = self.skel(2, 3, "manual")                          # other id, other source
        self.assertEqual(ck.shape_fingerprint(a), ck.shape_fingerprint(b))
        moved = self.skel(1, 3, "auto", pts=(10.0, 21.0))
        self.assertNotEqual(ck.shape_fingerprint(a), ck.shape_fingerprint(moved))
        flag = self.skel(1, 3, "auto")
        flag["elements"][1]["occluded"] = False
        self.assertNotEqual(ck.shape_fingerprint(a), ck.shape_fingerprint(flag))
        relabel = self.skel(1, 3, "auto")
        relabel["elements"][0]["label_id"] = 53
        self.assertNotEqual(ck.shape_fingerprint(a), ck.shape_fingerprint(relabel))

    def test_clear_rule_takes_auto_and_unedited_recorded_only(self):
        ours, edited = self.skel(1, 0, "manual"), self.skel(2, 0, "manual")
        ledger = {1: {"frame": 0, "fp": ck.shape_fingerprint(ours)},
                  2: {"frame": 0, "fp": ck.shape_fingerprint(edited)}}
        edited["elements"][0]["points"] = [11.0, 20.0]         # reviewer fixed it
        shapes = [ours, edited, self.skel(3, 0, "file"), self.skel(4, 0, "manual"),
                  self.skel(5, 7, "auto")]
        delete, kept = ck.tool_shapes_to_clear(shapes, ledger)
        self.assertEqual(sorted(s["id"] for s in delete), [1, 5])
        self.assertEqual([s["id"] for s in kept], [2])
        delete, kept = ck.tool_shapes_to_clear(shapes, ledger, frames=[7])
        self.assertEqual(([s["id"] for s in delete], kept), ([5], []))
        # without a ledger, manual and file shapes are never candidates
        delete, _ = ck.tool_shapes_to_clear(shapes, {})
        self.assertEqual([s["id"] for s in delete], [5])

    def test_push_records_only_new_ids_and_sends_manual(self):
        import tempfile
        from unittest import mock
        state, get, patch = self.fake_server([self.skel(1, 0, "file")])
        new = [ck.skeleton(5, 0, [ck.skeleton_element(51, 0, 1, 2)]),
               ck.skeleton(5, 1, [ck.skeleton_element(51, 1, 3, 4)])]
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(ck, "get", get), mock.patch.object(ck, "patch", patch):
            path = ck.ledger_path("https://cvat.example", 1655, root=d)
            self.assertEqual(ck.push_shapes("https://cvat.example", "t", 1655, new,
                                            source="manual", ledger=path), 2)
            book = ck.load_ledger(path)
        sent = state["sent"][0][1]["shapes"]
        self.assertEqual({s["source"] for s in sent}, {"manual"})
        self.assertEqual({e["source"] for s in sent for e in s["elements"]}, {"manual"})
        self.assertEqual(sorted(book), [9000, 9001])            # not the reference id 1
        self.assertEqual({v["frame"] for v in book.values()}, {0, 1})

    def test_push_without_a_ledger_keeps_the_old_behaviour(self):
        from unittest import mock
        state, get, patch = self.fake_server([])
        calls = []
        with mock.patch.object(ck, "get", lambda *a, **k: calls.append(a) or get(*a)), \
                mock.patch.object(ck, "patch", patch):
            ck.push_shapes("https://cvat.example", "t", 1,
                           [ck.skeleton(5, 0, [ck.skeleton_element(51, 0, 1, 2)])])
        self.assertEqual(calls, [])                            # no extra reads
        self.assertEqual(state["sent"][0][1]["shapes"][0]["source"], "auto")

    def test_push_then_clear_removes_only_our_unedited_shapes(self):
        import tempfile
        from unittest import mock
        state, get, patch = self.fake_server([self.skel(1, 0, "file"),
                                              self.skel(2, 1, "manual")])
        new = [ck.skeleton(5, f, [ck.skeleton_element(51, f, f + 1, 2)])
               for f in range(3)]
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(ck, "get", get), mock.patch.object(ck, "patch", patch):
            path = ck.ledger_path("https://cvat.example", 7, root=d)
            ck.push_shapes("https://cvat.example", "t", 7, new, source="manual",
                           ledger=path)
            fixed = next(s for s in state["shapes"] if s["id"] == 9001)
            fixed["elements"][0]["points"] = [99.0, 99.0]      # the reviewer's edit
            n = ck.clear_auto_shapes("https://cvat.example", "t", 7,
                                     lambda a, b: True, ledger=path)
            book = ck.load_ledger(path)
        self.assertEqual(n, 2)
        self.assertEqual(sorted(s["id"] for s in state["shapes"]), [1, 2, 9001])
        self.assertEqual(sorted(book), [9001])                 # deleted ids pruned

    def test_declining_the_clear_deletes_nothing_and_keeps_the_ledger(self):
        import tempfile
        from unittest import mock
        state, get, patch = self.fake_server([])
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(ck, "get", get), mock.patch.object(ck, "patch", patch):
            path = ck.ledger_path("https://cvat.example", 7, root=d)
            ck.push_shapes("https://cvat.example", "t", 7,
                           [ck.skeleton(5, 0, [ck.skeleton_element(51, 0, 1, 2)])],
                           source="manual", ledger=path)
            n = ck.clear_auto_shapes("https://cvat.example", "t", 7,
                                     lambda a, b: False, ledger=path)
            self.assertEqual((n, len(state["shapes"]), len(ck.load_ledger(path))),
                             (0, 1, 1))

    def test_the_cli_pushes_manual_by_default_and_wires_the_ledger(self):
        src = open(an.__file__, encoding="utf-8").read()
        # The default comes from the task (source_for), resolved before any push.
        self.assertRegex(src, r'"--source", choices=\("manual", "auto"\), default=None')
        self.assertIn("a.source = source_for(", src)
        self.assertIn("source=a.source", src)
        self.assertEqual(src.count("ledger=ck.ledger_path(a.host, a.job)"), 2)
        import types
        plan = an.write_plan(types.SimpleNamespace(job=7, push=True, clear=False), 4)
        self.assertIn("source=manual", plan[0])

    def test_only_lidar3d_defaults_to_source_auto(self):
        reg = an.load_registry()
        self.assertIn("lidar3d", reg)
        for task in reg:
            self.assertEqual(an.source_for(task), "auto" if task == "lidar3d" else "manual", task)
        self.assertEqual(an.source_for(None), "manual")
        self.assertEqual(an.source_for("lidar3d", "manual"), "manual")   # --source wins
        self.assertEqual(an.source_for("bbox", "auto"), "auto")
        import types
        for task, given, want in (("lidar3d", None, "auto"), ("tracking", None, "manual"),
                                  ("lidar3d", "manual", "manual")):
            a = types.SimpleNamespace(task=task, source=given, model="m", classes="",
                                      ensemble="")
            self.assertEqual(an.resolve_options(a, {"default_model": "m"}).source, want)

    def test_the_ledger_never_reaches_git(self):
        import os
        ign = os.path.join(os.path.dirname(ck.__file__), ".gitignore")
        if not os.path.exists(ign):
            self.skipTest("no .gitignore beside the kit (not the repo copy)")
        self.assertIn("ledger/", open(ign, encoding="utf-8").read().split())


class CoverageReport(unittest.TestCase):
    """framecheck.py: the per-frame verdict behind --report.

    The faces and bodies here are drawn to the two course guidelines, then
    broken one rule at a time, so every check is seen to pass AND to fire.
    """

    REGIONS = ["longmaytrai", "longmayphai", "songmui", "mattrai", "matphai",
               "moingoai", "moitrong"]

    def labels(self):
        import framecheck as cv
        out = [{"id": 900 + r, "name": name, "sublabels": [
            {"id": r * 100 + p, "name": str(p)} for p in cv.FACE_REGIONS[name]]}
            for r, name in enumerate(self.REGIONS)]
        out.append({"id": 800, "name": "person_vf17", "sublabels": [
            {"id": 8000 + j, "name": str(j)} for j in range(1, 18)]})
        return out

    def face_points(self):
        P = {}
        for i, x in enumerate(range(55, 86, 7)):
            P[i] = (x, 40)                                   # left brow 0-4
        for i, x in enumerate(range(115, 146, 7)):
            P[5 + i] = (x, 40)                               # right brow 5-9
        for i, y in enumerate((62, 72, 82, 92)):
            P[10 + i] = (100, y)                             # nose 10-13
        for base, cx in ((14, 70), (22, 130)):               # eyes, clockwise
            ring = [(cx - 15, 60), (cx - 8, 56), (cx, 55), (cx + 8, 56),
                    (cx + 15, 60), (cx + 8, 64), (cx, 65), (cx - 8, 64)]
            for k, pt in enumerate(ring):
                P[base + k] = pt
        outer = [(80, 120), (86, 114), (93, 112), (100, 112), (107, 112), (114, 114),
                 (120, 120), (114, 126), (107, 128), (100, 129), (93, 128), (86, 126)]
        inner = [(85, 120), (92, 118), (100, 117), (108, 118), (116, 120),
                 (108, 122), (100, 123), (92, 122)]
        for k, pt in enumerate(outer):
            P[30 + k] = pt
        for k, pt in enumerate(inner):
            P[42 + k] = pt
        return P

    def face(self, frame, P=None, outside=(), drop=()):
        import framecheck as cv
        P = P or self.face_points()
        out = []
        for r, name in enumerate(self.REGIONS):
            if name in drop:
                continue
            out.append({"frame": frame, "label_id": 900 + r, "type": "skeleton",
                        "source": "manual", "elements": [
                            {"label_id": r * 100 + p, "points": list(P[p]),
                             "outside": p in outside, "occluded": False}
                            for p in cv.FACE_REGIONS[name]]})
        return out

    def body(self, frame, swap=(), outside=(), same=None, occluded=()):
        pts = {1: (100.0, 50.0)}
        for r in range(2, 17, 2):
            pts[r], pts[r + 1] = (120.0 + r, 50.0 + 5 * r), (80.0 - r, 50.0 + 5 * r)
        for r in swap:
            pts[r], pts[r + 1] = pts[r + 1], pts[r]
        if same:
            pts[same[1]] = pts[same[0]]
        return {"frame": frame, "label_id": 800, "type": "skeleton", "source": "manual",
                "elements": [{"label_id": 8000 + j, "points": list(pts[j]),
                              "outside": j in outside, "occluded": j in occluded}
                             for j in range(1, 18)]}

    def rows(self, shapes, frames=(0,), **kw):
        import framecheck as cv
        return cv.frame_rows([{"number": n, "name": "f%d" % n} for n in frames],
                             shapes, self.labels(), **kw)

    def one(self, shapes, **kw):
        r = self.rows(shapes, **kw)[0]
        return r["status"], " | ".join(r["problems"])

    def test_a_guideline_face_and_body_pass_and_an_empty_frame_is_empty(self):
        rows = self.rows(self.face(0) + [self.body(1)], frames=(0, 1, 2))
        self.assertEqual([r["status"] for r in rows], ["ok", "ok", "empty"])
        self.assertEqual([r["objects"] for r in rows], [1, 1, 0])

    def test_each_face_rule_fires_on_its_own(self):
        cases = {
            "not above": lambda P: P.update({k: (P[k][0], 70) for k in range(0, 5)}),
            "outside the outer lip": lambda P: P.update({44: (100, 105)}),
            "nose tip 13": lambda P: P.update({13: (100, 115)}),
            "do not run down": lambda P: P.update({11: (100, 90)}),
            "corners 30/36": lambda P: P.update({30: (95, 120)}),
            "crosses itself": lambda P: P.update({15: (78, 66), 21: (62, 54)}),
        }
        for words, breakit in cases.items():
            P = self.face_points()
            breakit(P)
            status, text = self.one(self.face(0, P))
            self.assertEqual(status, "suspect", words)
            self.assertIn(words, text)

    def test_eyes_on_the_wrong_sides_is_flagged_and_stops_the_order_checks(self):
        P = self.face_points()
        for k in range(14, 22):
            P[k], P[k + 8] = P[k + 8], P[k]
        status, text = self.one(self.face(0, P))
        self.assertEqual(status, "suspect")
        self.assertIn("image's left", text)
        self.assertNotIn("not above", text)

    def test_missing_regions_points_outside_and_two_faces(self):
        status, text = self.one(self.face(0, drop=("moitrong",)))
        self.assertEqual(status, "incomplete")
        self.assertIn("moitrong", text)
        status, text = self.one(self.face(0, outside=(3, 40)))
        self.assertEqual((status, "2 face point(s) marked outside" in text), ("incomplete", True))
        status, text = self.one(self.face(0) + self.face(0))
        self.assertEqual(status, "suspect")
        self.assertIn("2 faces labelled", text)

    def test_each_body_rule_fires_and_occluded_twins_may_touch(self):
        self.assertEqual(self.one([self.body(0, swap=(6,))]),
                         ("suspect", "R joint left of its L twin: 6/7"))
        status, text = self.one([self.body(0, outside=(9, 11))])
        self.assertEqual(status, "incomplete")
        self.assertIn("2 of 17 joints not placed (9,11)", text)
        self.assertEqual(self.one([self.body(0, same=(12, 14))])[0], "suspect")
        self.assertEqual(self.one([self.body(0, same=(12, 14), occluded=(14,))])[0], "ok")
        # an outside pair is not judged on sides at all
        self.assertNotIn("twin", self.one([self.body(0, swap=(6,), outside=(7,))])[1])

    def test_suspect_outranks_incomplete_and_notes_count(self):
        status, _ = self.one([self.body(0, swap=(6,), outside=(9,))])
        self.assertEqual(status, "suspect")
        status, text = self.one([self.body(0)], notes={0: [("info", "hello")]})
        self.assertEqual((status, text), ("ok", "hello"))
        status, _ = self.one([self.body(0)], notes={0: [("suspect", "from a head crop")]})
        self.assertEqual(status, "suspect")

    def test_proposed_shapes_count_and_fill_an_empty_frame(self):
        r = self.rows([], proposed=self.face(0))[0]
        self.assertEqual((r["status"], r["proposed"], r["objects"]), ("ok", 7, 1))

    def test_render_lists_work_first_with_links_and_csv_has_every_frame(self):
        import framecheck as cv
        rows = self.rows(self.face(5) + [self.body(6, swap=(2,))], frames=(5, 6, 7))
        md = cv.render(rows, "Coverage of job 9",
                       lambda n: "https://cvat.example/tasks/1/jobs/9?frame=%d" % n)
        self.assertIn("3 frames: 1 empty, 1 suspect, 0 incomplete, 1 ok.", md)
        self.assertLess(md.index("[7](https://cvat.example/tasks/1/jobs/9?frame=7)"),
                        md.index("[6](https://cvat.example"))       # empty before suspect
        self.assertIn("## Frames with nothing flagged\n\n5", md)
        csv_text = cv.render(rows, "x", None, fmt="csv").splitlines()
        self.assertEqual(csv_text[0], "frame,status,objects,proposed,problems,name,link")
        self.assertEqual(len(csv_text), 4)

    def test_report_alone_is_read_only_and_is_an_action(self):
        import types
        base = dict(job=7, images=None, push=False, clear=False, stats=False,
                    dry_run=False, preview=None, show=False, report="r.md")
        self.assertTrue(an.report_only(types.SimpleNamespace(**base)))
        for flag in ("push", "clear", "stats", "dry_run", "show"):
            self.assertFalse(an.report_only(types.SimpleNamespace(**dict(base, **{flag: True}))), flag)
        self.assertFalse(an.report_only(types.SimpleNamespace(**dict(base, report=None))))
        self.assertFalse(an.report_only(types.SimpleNamespace(**dict(base, job=None, images="x"))))
        self.assertEqual(an.run_problems(types.SimpleNamespace(**base)), [])

    def fake_job(self, held):
        meta = {"start_frame": 30, "frames": [{"name": "a.jpg"}, {"name": "b.jpg"},
                                              {"name": "c.jpg"}], "deleted_frames": [32]}

        def get(host, path, token, binary=False):
            if path.endswith("/data/meta"):
                return meta
            if path.startswith("/api/labels"):
                return {"results": self.labels()}
            if path.endswith("/annotations"):
                return {"shapes": held}
            if path == "/api/jobs/1819":
                return {"id": 1819, "task_id": 442}
            raise AssertionError("unexpected read " + path)
        return get

    def test_main_report_only_reads_writes_the_file_and_never_writes_cvat(self):
        import contextlib
        import io
        import os
        import shutil
        import tempfile
        from unittest import mock
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        out = os.path.join(root, "sub", "cov.md")

        def refuse(*a, **k):
            raise AssertionError("a report-only run must not write or run a model")
        with mock.patch.object(an.ck, "token_for", lambda h, u: "t"), \
                mock.patch.object(an.ck, "get", self.fake_job(self.face(31))), \
                mock.patch.object(an.ck, "patch", refuse), \
                mock.patch.object(an.ck, "fetch_frames", refuse), \
                mock.patch.dict(an.ADAPTERS, {k: refuse for k in an.ADAPTERS}), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(an.main(["--job", "1819", "--host", "https://cvat.example",
                                      "--report", out]), 0)
        text = open(out, encoding="utf-8").read()
        self.assertIn("2 frames: 1 empty, 0 suspect, 0 incomplete, 1 ok.", text)  # 32 deleted
        self.assertIn("[30](https://cvat.example/tasks/442/jobs/1819?frame=30)", text)

    def test_main_dry_run_report_carries_proposed_shapes_and_adapter_notes(self):
        import contextlib
        import io
        import os
        import shutil
        import tempfile
        from unittest import mock
        frames = [dict(f, load=lambda: None) for f in JobFrameNumbers._frames(30, 3)]
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        out = os.path.join(root, "cov.csv")

        def adapter(fr, label_map, a):
            # as in the real adapter, the head-crop note sits on a frame that
            # got a shape; an empty frame outranks any note
            an.note(a, fr[2], "suspect", "face came from the head-crop pass")
            return [ck.rectangle(label_map["car"], f["index"], 1, 1, 4, 4)
                    for f in (fr[0], fr[2])], {}
        meta3 = {"start_frame": 30, "frames": [{"name": "a"}, {"name": "b"}, {"name": "c"}]}
        base_get = self.fake_job([])

        def get(host, path, token, binary=False):
            return meta3 if path.endswith("/data/meta") else base_get(host, path, token)
        with mock.patch.object(an.ck, "token_for", lambda h, u: "t"), \
                mock.patch.object(an.ck, "job_dimension", lambda h, t, j: "2d"), \
                mock.patch.object(an.ck, "fetch_frames", lambda *a, **k: frames), \
                mock.patch.object(an.ck, "label_ids", lambda h, t, j: {"car": 5}), \
                mock.patch.object(an.ck, "get", get), \
                mock.patch.dict(an.ADAPTERS, {"bbox": adapter}), \
                contextlib.redirect_stderr(io.StringIO()):
            an.main(["--task", "bbox", "--job", "1819", "--host", "https://cvat.example",
                     "--model", "yolo11n.pt", "--ensemble", "", "--dry-run",
                     "--report", out])
        rows = {r.split(",")[0]: r for r in open(out, encoding="utf-8").read().splitlines()[1:]}
        self.assertTrue(rows["30"].startswith("30,ok,1,1,"), rows["30"])   # would add one box
        self.assertTrue(rows["31"].startswith("31,empty,"), rows["31"])
        self.assertTrue(rows["32"].startswith("32,suspect,1,1,"), rows["32"])
        self.assertIn("head-crop", rows["32"])

    def test_offline_labels_name_the_placeholder_ids_like_a_real_job(self):
        import types
        a = types.SimpleNamespace(task="skeleton", skeleton_label="person")
        labs = an.offline_labels(a, {"person": 3, "car": 4})
        subs = {s["id"]: s["name"] for s in next(l for l in labs if l["name"] == "person")["sublabels"]}
        ids = an.placeholder_joint_ids()
        self.assertEqual(subs[ids["nose"]], "1")
        self.assertEqual(subs[ids[an.COCO17[-1]]], "17")
        a = types.SimpleNamespace(task="faceskel", skeleton_label=None, point_table=an.FACE50)
        labs = an.offline_labels(a, {lab: 90000 + i for i, lab in enumerate(sorted(an.FACE50))})
        named = {s["name"] for l in labs for s in l["sublabels"]}
        self.assertEqual(named, {str(p) for pts in an.FACE50.values() for p in pts})


class HeadCropGate(unittest.TestCase):
    """face_check / face_rejection: the guideline gate on head-crop faces.

    Faces are built as mediapipe would hand them over (478 landmarks), with
    the FACE50 landmarks moved to a guideline-shaped face, so the gate is
    tested through the real point table rather than a copy of it.
    """

    def mesh(self, P=None):
        P = P or CoverageReport.face_points(None)
        pts = [(0.0, 0.0)] * 478
        for lab, m in an.FACE50.items():
            for p, idx in m.items():
                pts[idx] = tuple(float(v) for v in P[int(p)])
        return pts

    def test_a_guideline_face_passes_and_each_shape_rule_rejects(self):
        self.assertEqual(an.face_check(self.mesh(), an.FACE50, 640, 480), [])
        self.assertIsNone(an.face_rejection(self.mesh(), an.FACE50, 640, 480))
        breaks = {
            "is not above": lambda P: P.update({k: (P[k][0], 70) for k in range(0, 5)}),
            "do not run down": lambda P: P.update({11: (100, 90)}),
            "crosses itself": lambda P: P.update({15: (78, 66), 21: (62, 54)}),
            "image's left": lambda P: [P.update({k: P[k + 8], k + 8: P[k]}) for k in range(14, 22)],
        }
        for words, breakit in breaks.items():
            P = CoverageReport.face_points(None)
            breakit(P)
            why = an.face_rejection(self.mesh(P), an.FACE50, 640, 480)
            self.assertIsNotNone(why, words)
            self.assertIn(words, why)

    def test_mouth_rules_report_but_never_reject(self):
        for change in ({44: (100, 105)}, {30: (95, 120)}):
            P = CoverageReport.face_points(None)
            P.update(change)
            self.assertTrue(an.face_check(self.mesh(P), an.FACE50, 640, 480))
            self.assertIsNone(an.face_rejection(self.mesh(P), an.FACE50, 640, 480))

    def test_points_outside_the_picture_do_not_reject(self):
        self.assertIsNone(an.face_rejection(self.mesh(), an.FACE50, 90, 90))
        levels = {lv for lv, _ in an.face_check(self.mesh(), an.FACE50, 90, 90)}
        self.assertEqual(levels, {"incomplete"})

    def test_a_table_of_other_regions_gives_no_verdict(self):
        other = {"anything": {"0": 1, "1": 2}}
        self.assertEqual(an.face_check(self.mesh(), other, 640, 480), [])

    def test_the_corner_points_sit_on_mediapipes_corners(self):
        # guideline 2.1: 30/36 outer and 42/46 inner are the mouth corners;
        # 61/291 and 78/308 are mediapipe's corner landmarks.
        self.assertEqual((an.FACE50["moingoai"]["30"], an.FACE50["moingoai"]["36"]), (61, 291))
        self.assertEqual((an.FACE50["moitrong"]["42"], an.FACE50["moitrong"]["46"]), (78, 308))

    def test_the_adapter_drops_a_broken_head_crop_face_and_keeps_a_good_one(self):
        import contextlib
        import io
        import sys
        import types
        from unittest import mock
        good = self.mesh()
        P = CoverageReport.face_points(None)
        P.update({k: (P[k][0], 70) for k in range(0, 5)})
        bad = self.mesh(P)

        class Det:
            def detect(self, image):
                return types.SimpleNamespace(face_landmarks=[])
        fake_mp = types.SimpleNamespace(Image=lambda **k: None,
                                        ImageFormat=types.SimpleNamespace(SRGB=1))
        img = __import__("PIL.Image").Image.new("RGB", (640, 480))
        frames = [{"index": i, "number": i, "name": "f%d" % i, "width": 640,
                   "height": 480, "load": lambda: img} for i in range(2)]
        crops = iter([[bad], [good]])
        labels = {lab: 900 + i for i, lab in enumerate(sorted(an.FACE50))}
        for keep in (True, False):
            crops = iter([[bad], [good]])
            a = types.SimpleNamespace(point_table=an.FACE50, max_subjects=1, face_conf=0.3,
                                      head_crop=True, head_model="x", trust_weights=False,
                                      face_upscale=1, rescue_check=keep, frame_notes={},
                                      crop_turns="")      # the gate alone, one try per box
            with mock.patch.object(an, "_mp_landmarker", lambda *k: (fake_mp, Det())), \
                    mock.patch.object(an, "_head_boxes", lambda *k: [((0, 0, 9, 9), 0.0)]), \
                    mock.patch.object(an, "_faces_in_crop", lambda *k, **kw: next(crops)), \
                    mock.patch.object(an, "resolve_weights", lambda *k: "x"), \
                    mock.patch.dict(sys.modules, {"ultralytics": types.SimpleNamespace(YOLO=lambda p: object())}), \
                    contextlib.redirect_stderr(io.StringIO()):
                shapes, _ = an.adapter_face_skeleton(frames, labels, a)
            on = sorted({s["frame"] for s in shapes})
            if keep:
                self.assertEqual(on, [1])                       # frame 0's face dropped
                self.assertIn("rejected", a.frame_notes[0][0][1])
            else:
                self.assertEqual(on, [0, 1])                    # --no-rescue-check keeps it


class TurnsAndRefit(unittest.TestCase):
    """--crop-turns and refit_face, from the job 2010 sweep (2026-11-19)."""

    def mesh(self, P=None, shift=0.0):
        pts = HeadCropGate.mesh(None, P)
        return [(x + shift, y) for x, y in pts]

    def mouth_broken(self, shift=0.0):
        P = CoverageReport.face_points(None)
        P[44] = (100, 105)                       # inner lip point outside the outer lip
        return self.mesh(P, shift)

    def test_crop_turns_parse(self):
        self.assertEqual(an.crop_turns("20,40"), [20.0, 40.0])
        self.assertEqual(an.crop_turns("-20, 40"), [20.0, 40.0])
        self.assertEqual(an.crop_turns(""), [])

    def test_face_apart_is_zero_for_the_same_face_and_large_for_another(self):
        self.assertEqual(an.face_apart(self.mesh(), self.mesh(), an.FACE50), 0.0)
        self.assertGreater(an.face_apart(self.mesh(), self.mesh(shift=200), an.FACE50), 1.0)
        self.assertLess(an.face_apart(self.mesh(), self.mesh(shift=2), an.FACE50), 0.10)

    def test_refit_takes_the_same_face_with_fewer_rules(self):
        new, how = an.refit_face(self.mouth_broken(), [("2x", lambda: self.mesh(shift=1))],
                                 an.FACE50, 640, 480)
        self.assertEqual(how, "2x")
        self.assertEqual(an.face_check(new, an.FACE50, 640, 480), [])

    def test_refit_refuses_another_face_a_shape_break_or_no_gain(self):
        P = CoverageReport.face_points(None)
        P.update({k: (P[k][0], 70) for k in range(0, 5)})        # brows below eyes
        for alt in (self.mesh(shift=200),                       # a different face
                    self.mesh(P),                               # breaks a shape rule
                    self.mouth_broken(shift=1)):                # no fewer rules
            old = self.mouth_broken()
            new, how = an.refit_face(old, [("x", lambda alt=alt: alt)], an.FACE50, 640, 480)
            self.assertIsNone(how)
            self.assertIs(new, old)

    def test_refit_refuses_a_shape_break_even_with_fewer_rules(self):
        P = CoverageReport.face_points(None)
        P[44] = (100, 105)                       # inner lip outside the outer lip
        P[30] = (95, 120)                        # and corner 30 not at the end
        two_mouth_rules = self.mesh(P)
        Q = CoverageReport.face_points(None)
        Q.update({k: (Q[k][0], 61) for k in range(0, 5)})   # brow just below its eye
        one_shape_rule = self.mesh(Q)
        self.assertEqual(sum(1 for lv, _ in an.face_check(two_mouth_rules, an.FACE50, 640, 480)
                             if lv == "suspect"), 2)
        self.assertIsNotNone(an.face_rejection(one_shape_rule, an.FACE50, 640, 480))
        self.assertLess(an.face_apart(two_mouth_rules, one_shape_rule, an.FACE50), 0.10)
        new, how = an.refit_face(two_mouth_rules, [("x", lambda: one_shape_rule)],
                                 an.FACE50, 640, 480)
        self.assertIsNone(how)

    def test_refit_does_not_rerun_the_model_for_a_clean_face(self):
        def boom():
            raise AssertionError("a clean face must not trigger another model run")
        new, how = an.refit_face(self.mesh(), [("2x", boom)], an.FACE50, 640, 480)
        self.assertIsNone(how)

    def adapter(self, plain=None, crop_on_turn=None, plain_2x=None, **flags):
        """Run adapter_face_skeleton on one fake frame. `plain` is what the full
        frame yields, `plain_2x` what the 2x copy yields, `crop_on_turn` the
        turn at which a head crop finds a good face."""
        import contextlib
        import io
        import sys
        import types
        from unittest import mock
        W, H = 640, 480

        def lms(pts):
            return [types.SimpleNamespace(x=x / W, y=y / H) for x, y in pts]

        class Det:
            def detect(self, image):
                big = image.shape[1] > W
                got = plain_2x if big else plain
                return types.SimpleNamespace(face_landmarks=[lms(got)] if got else [])
        fake_mp = types.SimpleNamespace(Image=lambda image_format, data: data,
                                        ImageFormat=types.SimpleNamespace(SRGB=1))
        img = __import__("PIL.Image").Image.new("RGB", (W, H))
        frames = [{"index": 0, "number": 0, "name": "f0", "width": W, "height": H,
                   "load": lambda: img}]
        labels = {lab: 900 + i for i, lab in enumerate(sorted(an.FACE50))}
        tried = []

        def crop(mp, det, im, box, roll=0.0, min_side=256.0, min_roll=15.0):
            tried.append(roll)
            return [self.mesh()] if crop_on_turn is not None and roll == crop_on_turn else []
        a = types.SimpleNamespace(point_table=an.FACE50, max_subjects=1, face_conf=0.3,
                                  head_crop=True, head_model="x", trust_weights=False,
                                  face_upscale=1, rescue_check=True, frame_notes={},
                                  crop_turns="20,40", refit=True)
        for k, v in flags.items():
            setattr(a, k, v)
        with mock.patch.object(an, "_mp_landmarker", lambda *k: (fake_mp, Det())), \
                mock.patch.object(an, "_head_boxes", lambda *k: [((0, 0, 99, 99), 5.0)]), \
                mock.patch.object(an, "_faces_in_crop", crop), \
                mock.patch.object(an, "resolve_weights", lambda *k: "x"), \
                mock.patch.dict(sys.modules, {"ultralytics": types.SimpleNamespace(YOLO=lambda p: object())}), \
                contextlib.redirect_stderr(io.StringIO()):
            shapes, _ = an.adapter_face_skeleton(frames, labels, a)
        return shapes, a.frame_notes, tried

    def test_a_turned_crop_rescues_a_face_the_pose_tilt_missed(self):
        shapes, notes, tried = self.adapter(crop_on_turn=20.0)
        self.assertEqual(len(shapes), 7)
        self.assertEqual(tried[:2], [5.0, 20.0])          # pose tilt first, then turns
        shapes, _, tried = self.adapter(crop_on_turn=20.0, crop_turns="")
        self.assertEqual((shapes, tried), ([], [5.0]))     # "" = the old behaviour

    def test_the_adapter_refits_a_rule_breaking_face_from_the_2x_copy(self):
        shapes, notes, _ = self.adapter(plain=self.mouth_broken(), plain_2x=self.mesh(shift=1))
        self.assertIn("refitted from a 2x copy", " ".join(t for _, t in notes[0]))
        lip = [s for s in shapes if s["label_id"] == 900 + sorted(an.FACE50).index("moitrong")][0]
        p44 = [e for e in lip["elements"]
               if e["label_id"] == an.placeholder_face_ids(an.FACE50)["moitrong"]["44"]][0]
        self.assertNotEqual(p44["points"][1], 105.0)       # the broken point is gone
        shapes, notes, _ = self.adapter(plain=self.mouth_broken(), plain_2x=self.mesh(shift=1),
                                        refit=False)
        self.assertNotIn(0, notes)                          # --no-refit keeps the first fit


class FaceOrigins(unittest.TestCase):
    """How a face was made survives the run: ledger "how" + ledger_notes.

    Found on job 2010, 2026-11-20: the report after a second run showed the
    first run's four head-crop faces as ok, because only the run in hand
    left notes."""

    def shape(self, sid, frame, x=10.0):
        return {"id": sid, "frame": frame, "label_id": 5, "type": "skeleton",
                "points": [], "occluded": False, "outside": False, "rotation": 0.0,
                "source": "manual", "elements": [
                    {"label_id": 51, "points": [x, 20.0], "outside": False, "occluded": False}]}

    def book(self, shapes, how):
        return {s["id"]: {"frame": s["frame"], "fp": ck.shape_fingerprint(s), "how": how}
                for s in shapes}

    def test_an_unedited_head_crop_face_stays_suspect(self):
        s = [self.shape(1, 106), self.shape(2, 106)]
        notes = an.ledger_notes(s, self.book(s, "head crop"))
        self.assertEqual(notes[106][0][0], "suspect")
        self.assertIn("head-crop pass in an earlier run", notes[106][0][1])

    def test_an_edited_head_crop_face_drops_to_info(self):
        s = [self.shape(1, 106), self.shape(2, 106)]
        book = self.book(s, "head crop")
        s[1]["elements"][0]["points"] = [11.0, 20.0]       # a reviewer moved one point
        notes = an.ledger_notes(s, book)
        self.assertEqual(notes[106][0][0], "info")
        self.assertIn("edited since the push", notes[106][0][1])

    def test_a_refit_is_info_and_no_how_is_nothing(self):
        s = [self.shape(1, 99)]
        self.assertEqual(an.ledger_notes(s, self.book(s, "refit from a 2x copy"))[99][0],
                         ("info", "face was a refit from a 2x copy in an earlier run"))
        plain = {1: {"frame": 99, "fp": ck.shape_fingerprint(s[0])}}
        self.assertEqual(an.ledger_notes(s, plain), {})
        self.assertEqual(an.ledger_notes(s, {}), {})

    def test_push_writes_how_into_the_ledger(self):
        import tempfile
        from unittest import mock
        state, get, patch = ManualSourceAndLedger.fake_server(None, [])
        new = [ck.skeleton(5, 30, [ck.skeleton_element(51, 30, 1, 2)]),
               ck.skeleton(5, 31, [ck.skeleton_element(51, 31, 3, 4)])]
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(ck, "get", get), mock.patch.object(ck, "patch", patch):
            path = ck.ledger_path("https://cvat.example", 2010, root=d)
            ck.push_shapes("https://cvat.example", "t", 2010, new, source="manual",
                           ledger=path, origins={31: "head crop"})
            book = ck.load_ledger(path)
        hows = {v["frame"]: v.get("how") for v in book.values()}
        self.assertEqual(hows, {30: None, 31: "head crop"})

    def test_the_adapter_records_the_origin_of_each_face(self):
        t = TurnsAndRefit()
        a_origins = {}
        t.adapter(crop_on_turn=20.0, face_origins=a_origins)
        self.assertEqual(a_origins, {0: "head crop"})
        a_origins = {}
        t.adapter(plain=t.mouth_broken(), plain_2x=t.mesh(shift=1), face_origins=a_origins)
        self.assertEqual(a_origins, {0: "refit from a 2x copy"})
        a_origins = {}
        t.adapter(plain=t.mesh(), face_origins=a_origins)          # a clean plain face
        self.assertEqual(a_origins, {})

    def test_main_push_carries_the_origins_into_the_ledger(self):
        import contextlib
        import io
        import os
        import shutil
        import tempfile
        from unittest import mock
        frames = [dict(f, load=lambda: None) for f in JobFrameNumbers._frames(30, 2)]
        state, get, patch = ManualSourceAndLedger.fake_server(None, [])
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)

        def adapter(fr, label_map, a):
            an.origin(a, fr[1], "head crop")
            return [ck.rectangle(label_map["car"], f["index"], 1, 1, 4, 4) for f in fr], {}
        with mock.patch.object(an.ck, "token_for", lambda h, u: "t"), \
                mock.patch.object(an.ck, "job_dimension", lambda h, t, j: "2d"), \
                mock.patch.object(an.ck, "fetch_frames", lambda *a, **k: frames), \
                mock.patch.object(an.ck, "label_ids", lambda h, t, j: {"car": 5}), \
                mock.patch.object(an.ck, "get", get), \
                mock.patch.object(an.ck, "patch", patch), \
                mock.patch.object(an.ck, "verify_push", lambda h, t, j: "ok"), \
                mock.patch.object(an.ck, "LEDGER_DIR", root), \
                mock.patch.dict(an.ADAPTERS, {"bbox": adapter}), \
                contextlib.redirect_stderr(io.StringIO()):
            an.main(["--task", "bbox", "--job", "1819", "--host", "http://localhost:8080",
                     "--model", "yolo11n.pt", "--ensemble", "", "--push"])
        book = ck.load_ledger(ck.ledger_path("http://localhost:8080", 1819, root=root))
        self.assertEqual({v["frame"]: v.get("how") for v in book.values()},
                         {30: None, 31: "head crop"})

    def test_report_only_flags_an_earlier_head_crop_face_from_the_ledger(self):
        import contextlib
        import io
        import os
        import shutil
        import tempfile
        from unittest import mock
        cov = CoverageReport()
        held = cov.face(31)
        for i, s in enumerate(held):
            s["id"] = 700 + i
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        ck.save_ledger(ck.ledger_path("https://cvat.example", 1819, root=root),
                       {s["id"]: {"frame": 31, "fp": ck.shape_fingerprint(s), "how": "head crop"}
                        for s in held})
        out = os.path.join(root, "cov.md")
        with mock.patch.object(an.ck, "token_for", lambda h, u: "t"), \
                mock.patch.object(an.ck, "get", cov.fake_job(held)), \
                mock.patch.object(an.ck, "LEDGER_DIR", root), \
                contextlib.redirect_stderr(io.StringIO()):
            an.main(["--job", "1819", "--host", "https://cvat.example", "--report", out])
        text = open(out, encoding="utf-8").read()
        self.assertIn("1 suspect", text)
        self.assertIn("head-crop pass in an earlier run", text)


class LabelSpellings(unittest.TestCase):
    """One label, two spellings: "traffic light" and "traffic_light".

    Found on 2026-11-20. fix() gives a COCO traffic light the Cityscapes
    spelling, BDD100K jobs and the Day 11 demo ask for it with a space, and
    every light the detector found was dropped on the way out.
    """

    def test_job_label_name_finds_the_other_spelling(self):
        self.assertEqual(an.job_label_name("traffic_light", {"traffic light": 9}),
                         "traffic light")
        self.assertEqual(an.job_label_name("traffic light", {"traffic_light": 9}),
                         "traffic_light")
        # the exact spelling still wins when a job has both
        both = {"traffic light": 1, "traffic_light": 2}
        self.assertEqual(an.job_label_name("traffic_light", both), "traffic_light")
        # a renamed COCO class gets the same treatment: stop sign -> traffic sign
        self.assertEqual(an.job_label_name("stop sign", {"traffic_sign": 4}),
                         "traffic_sign")
        # and a class the job really lacks is still one the caller rejects
        self.assertNotIn(an.job_label_name("traffic_light", {"car": 1}), {"car": 1})

    def test_label_twin_and_both_spellings(self):
        self.assertEqual(an.label_twin("traffic light"), "traffic_light")
        self.assertEqual(an.label_twin("traffic_light"), "traffic light")
        self.assertEqual(an.label_twin("car"), "car")
        self.assertEqual(an.both_spellings(["traffic sign", "car"]),
                         {"traffic sign", "traffic_sign", "car"})

    def test_the_classes_flag_selects_either_spelling(self):
        import types
        a = types.SimpleNamespace(model="m", classes="traffic light, car",
                                  ensemble="", task="bbox")
        an.resolve_options(a, {"default_model": "m"})
        self.assertEqual(a.wanted, {"traffic light", "traffic_light", "car"})

    def _detect(self, label_map, wanted):
        import contextlib
        import io
        import sys
        import types
        from unittest import mock

        class Box:
            def __init__(self, cls, xyxy):
                self.cls, self.xyxy, self.conf = cls, [xyxy], 0.9

        class Yolo:
            names = {0: "traffic light", 1: "stop sign", 2: "car"}

            def __init__(self, weights):
                pass

            def predict(self, img, conf=0.25, verbose=False):
                return [types.SimpleNamespace(boxes=[Box(0, [10, 10, 20, 30]),
                                                     Box(1, [40, 10, 60, 30]),
                                                     Box(2, [70, 40, 120, 80])])]
        ul = types.ModuleType("ultralytics")
        ul.YOLO = Yolo
        a = types.SimpleNamespace(model="m.pt", trust_weights=False, ensemble=[],
                                  wanted=wanted, conf=0.25, iou_match=0.5,
                                  min_agreement=0.0)
        frames = [{"index": 0, "name": "f.png", "width": 160, "height": 100,
                   "load": lambda: np.zeros((100, 160, 3), np.uint8)}]
        with mock.patch.dict(sys.modules, {"ultralytics": ul}), \
                mock.patch.object(an, "resolve_weights", lambda w, t: w), \
                contextlib.redirect_stderr(io.StringIO()):
            shapes, totals = an.adapter_bbox(frames, label_map, a)
        return sorted(s["label_id"] for s in shapes)

    def test_bbox_keeps_a_light_on_a_job_that_spells_it_with_a_space(self):
        self.assertEqual(self._detect({"traffic light": 1, "traffic sign": 2}, None), [1, 2])

    def test_bbox_keeps_a_light_when_the_wanted_set_has_both_spellings(self):
        # the Day 11 demo's situation: a label map holding BOTH spellings
        labels = {"traffic_light": 7, "traffic light": 8, "traffic sign": 9, "car": 3}
        self.assertEqual(self._detect(labels, an.both_spellings({"traffic light",
                                                                  "traffic sign"})), [7, 9])
        # asking with one spelling only is what lost every light
        self.assertEqual(self._detect(labels, {"traffic light", "traffic sign"}), [9])


class AreaSmoothing(unittest.TestCase):
    """smooth_region and the drivable adapter's use of it.

    The staircase and the two-regions case are the two things that went wrong
    on real frames: polygons that looked like stairs, and a first fix that
    fused the ego lane with its neighbours.
    """

    def stairs(self):
        """A region whose top edge climbs in 8 px steps."""
        m = np.zeros((360, 640), bool)
        for j in range(28):
            m[200 + 4 * j:, 200 + 8 * j:208 + 8 * j] = True
        return m

    def test_sigma_zero_is_the_mask_itself(self):
        m = self.stairs()
        self.assertTrue(np.array_equal(an.smooth_region(m, 0), m))

    def test_a_straight_edge_stays_where_it_was(self):
        m = np.zeros((60, 80), bool)
        m[:, :40] = True
        s = an.smooth_region(m, 3.0)
        self.assertTrue(s[30, 39])
        self.assertFalse(s[30, 40])

    def test_two_regions_a_lane_line_apart_stay_two(self):
        a = np.zeros((60, 100), bool)
        b = np.zeros((60, 100), bool)
        a[:, 10:41] = True                      # ends at column 40
        b[:, 44:80] = True                      # starts at column 44
        sa, sb = an.smooth_region(a, 3.0), an.smooth_region(b, 3.0)
        self.assertFalse((sa & sb).any())
        self.assertFalse(sa[:, 41:].any())      # neither grows into the gap
        self.assertFalse(sb[:, :44].any())

    def test_a_staircase_loses_its_treads_and_keeps_its_area(self):
        m = self.stairs()
        old = an.mask_to_polygons(m, 200, an.DEFAULT_EPSILON)
        new = an.mask_to_polygons(an.smooth_region(m, an.DEFAULT_AREA_BLUR), 200,
                                  an.DEFAULT_AREA_EPSILON)
        self.assertEqual((len(old), len(new)), (1, 1))
        self.assertGreater(len(old[0]), 40)             # one vertex pair per step
        self.assertLess(len(new[0]), len(old[0]) // 4)
        area = float(an.smooth_region(m, an.DEFAULT_AREA_BLUR).sum())
        self.assertAlmostEqual(area / float(m.sum()), 1.0, delta=0.03)

    def _adapter(self, **kw):
        import contextlib
        import io
        import sys
        import types
        from unittest import mock
        scores = np.zeros((2, 360, 640), np.float32)
        scores[0] = 1.0
        ego = self.stairs()                              # reaches the bottom centre
        other = np.zeros((360, 640), bool)
        other[220:, 430:600] = True                      # 6 px right of the ego region
        scores[1][ego | other] = 3.0

        class Interp:
            def __init__(self, model_path=None):
                pass

            def allocate_tensors(self):
                pass

            def get_input_details(self):
                return [{"index": 0}]

            def get_output_details(self):
                return [{"index": 1}, {"index": 2}]

            def set_tensor(self, index, value):
                pass

            def invoke(self):
                pass

            def get_tensor(self, index):
                return scores[None]
        pkg = types.ModuleType("ai_edge_litert")
        mod = types.ModuleType("ai_edge_litert.interpreter")
        mod.Interpreter = Interp
        a = types.SimpleNamespace(min_area=200.0, wanted=None, epsilon=an.DEFAULT_EPSILON)
        for k, v in kw.items():
            setattr(a, k, v)
        frames = [{"index": 0, "name": "f.png", "width": 640, "height": 360,
                   "load": lambda: np.zeros((360, 640, 3), np.uint8)}]
        with mock.patch.dict(sys.modules, {"ai_edge_litert": pkg,
                                           "ai_edge_litert.interpreter": mod}), \
                mock.patch.object(an, "ensure_litert_model", lambda kind: "x"), \
                contextlib.redirect_stderr(io.StringIO()):
            shapes, totals = an.adapter_drivable(
                frames, {"area/direct": 1, "area/alternative": 2}, a)
        return shapes, totals

    def test_the_adapter_smooths_each_region_and_keeps_them_apart(self):
        raw, raw_totals = self._adapter(area_blur=0.0, area_epsilon=an.DEFAULT_EPSILON)
        new, new_totals = self._adapter()
        self.assertEqual(raw_totals, {"area/direct": 1, "area/alternative": 1})
        self.assertEqual(new_totals, raw_totals)         # still two regions, same split
        count = lambda shapes: sum(len(s["points"]) // 2 for s in shapes)  # noqa: E731
        self.assertLess(count(new), count(raw) // 4)
        # both halves of the fix do work: the blur alone leaves more points
        # than the blur with the area's own simplification
        blur_only, _ = self._adapter(area_epsilon=an.DEFAULT_EPSILON)
        self.assertLess(count(new), count(blur_only))


class RoadSceneChecks(unittest.TestCase):
    """roadscene.py on synthetic pictures whose answer is known by construction."""

    W, H = 400, 300

    def road(self, grey=70):
        return np.full((self.H, self.W, 3), grey, np.uint8), np.ones((self.H, self.W), bool)

    def judge(self, bgr, road, pts):
        import cv2
        import roadscene as rs
        ev = rs.lane_evidence(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB), road, pts)
        return ev, rs.lane_verdict(ev), rs.paint_colour(ev)

    def test_a_white_line_and_a_yellow_line_are_kept_with_their_colour(self):
        import cv2
        for bgr_colour, name in (((235, 235, 235), "white"), ((0, 200, 230), "yellow")):
            bgr, road = self.road()
            cv2.line(bgr, (100, 280), (180, 60), bgr_colour, 5)
            ev, verdict, colour = self.judge(bgr, road, [(100, 280), (140, 170), (180, 60)])
            self.assertEqual((verdict, colour), ("keep", name))
            self.assertGreater(ev["painted"], 0.9)
            self.assertEqual(ev["both"], 1.0)

    def test_a_line_across_the_road_is_a_cross_line(self):
        import cv2
        bgr, road = self.road()
        cv2.line(bgr, (50, 150), (350, 154), (235, 235, 235), 5)
        self.assertEqual(self.judge(bgr, road, [(50, 150), (350, 154)])[1], "cross")

    def test_a_speck_is_too_short(self):
        import cv2
        bgr, road = self.road()
        cv2.line(bgr, (100, 100), (102, 103), (235, 235, 235), 3)
        self.assertEqual(self.judge(bgr, road, [(100, 100), (102, 103)])[1], "short")

    def test_a_kerb_is_an_edge_but_a_painted_edge_line_is_kept(self):
        import cv2
        for grey, want in ((95, "edge"), (235, "keep")):
            bgr, road = self.road()
            road[:, 200:] = False                        # nothing drivable right of x=200
            cv2.line(bgr, (199, 290), (199, 40), (grey, grey, grey), 5)
            ev, verdict, _ = self.judge(bgr, road, [(199, 290), (199, 40)])
            self.assertLess(ev["both"], 0.5)
            self.assertEqual(verdict, want, grey)

    def test_bare_road_has_no_paint_and_a_third_painted_is_weak(self):
        import cv2
        bgr, road = self.road()
        self.assertEqual(self.judge(bgr, road, [(300, 290), (280, 110)])[1], "nopaint")
        for y in (280, 200, 130):                        # three 14 px dashes in 180 px
            cv2.line(bgr, (250, y), (250, y - 14), (235, 235, 235), 5)
        ev, verdict, _ = self.judge(bgr, road, [(250, 290), (250, 110)])
        self.assertEqual(verdict, "weak")
        self.assertTrue(0.15 <= ev["painted"] < 0.40, ev["painted"])

    def test_the_verdict_boundaries(self):
        import roadscene as rs
        base = {"angle": 45.0, "length": 0.2, "both": 1.0, "painted": 0.9,
                "contrast": 90.0, "shift": 0.0}
        cases = [({"angle": 6.9}, "cross"), ({"angle": 7.1}, "keep"),
                 ({"length": 0.011}, "short"), ({"length": 0.013}, "keep"),
                 ({"both": 0.49, "contrast": 39.0}, "edge"),
                 ({"both": 0.49, "contrast": 41.0}, "keep"),
                 ({"both": 0.49, "contrast": None}, "edge"),
                 ({"both": 0.51, "contrast": 10.0, "painted": 0.9}, "keep"),
                 ({"painted": 0.14}, "nopaint"), ({"painted": 0.16}, "weak"),
                 ({"painted": 0.39}, "weak"), ({"painted": 0.41}, "keep")]
        for change, want in cases:
            self.assertEqual(rs.lane_verdict(dict(base, **change)), want, change)
        self.assertEqual(rs.paint_colour(dict(base, shift=None)), "other")
        self.assertEqual(rs.paint_colour(dict(base, shift=8.4)), "white")
        self.assertEqual(rs.paint_colour(dict(base, shift=8.6)), "yellow")
        self.assertEqual(set(rs.REASONS), set(rs.VERDICTS) - {"keep"})

    def test_class_boxes_drop_specks_and_merge_keeps_only_new_objects(self):
        import roadscene as rs
        sem = np.zeros((60, 80), np.uint8)
        sem[10:18, 20:30] = 7                            # 10 wide, 8 tall
        sem[40:43, 50:53] = 7                            # a 3 px speck
        self.assertEqual(rs.class_boxes(sem, 7), [[20.0, 10.0, 30.0, 18.0]])
        self.assertEqual(rs.class_boxes(sem, 7, min_side=2, min_px=4),
                         [[20.0, 10.0, 30.0, 18.0], [50.0, 40.0, 53.0, 43.0]])
        primary = [[10, 10, 30, 30]]
        extra = [[12, 12, 28, 28],                       # inside a primary box
                 [100, 100, 120, 120],                   # new
                 [101, 101, 119, 119],                   # the same new object again
                 [26, 26, 60, 60]]                       # overlaps a corner only
        self.assertEqual(rs.merge_boxes(primary, extra),
                         [[100, 100, 120, 120], [26, 26, 60, 60]])
        self.assertEqual(primary, [[10, 10, 30, 30]])
        # a tight box well inside a loose one overlaps it by 1% and is still
        # the same object: that is what the centre rule is for
        self.assertEqual(rs.merge_boxes([[10, 10, 110, 110]], [[50, 50, 60, 60]]), [])
        self.assertEqual(rs.merge_boxes([[50, 50, 60, 60]], [[10, 10, 110, 110]]), [])
        self.assertEqual(rs.scale_boxes([[10, 20, 30, 40]], 0.5, 0.25), [[5.0, 5.0, 15.0, 10.0]])

    def test_second_opinion_is_the_share_of_agreeing_pixels(self):
        import roadscene as rs
        sem = np.zeros((40, 40), np.uint8)
        other = np.zeros((40, 40), np.uint8)
        sem[10:20, 10:20] = 7
        other[10:20, 10:15] = 7                          # half of them
        self.assertAlmostEqual(rs.second_opinion([10, 10, 20, 20], sem, other, 7), 0.5)
        self.assertEqual(rs.second_opinion([25, 25, 35, 35], sem, other, 7), 0.0)
        self.assertEqual(rs.second_opinion([10, 10, 20, 20], sem, sem, 7), 1.0)


class Day11Demo(unittest.TestCase):
    """demo_day11.run_adapters end to end, with fake models and a fake scene.

    Frame 0 holds one real lane line, one crosswalk bar, one line on bare
    road and one line a third painted; a detector light and sign; segmenter
    pixels for a second light, a sign both segmenters see and a sign only one
    sees. Frame 1 has no area from the lane model, so the segmenter's road
    stands in.
    """

    W, H = 400, 300

    def build(self):
        import cv2
        import demo
        import demo_day11 as d11
        from PIL import Image
        bgr = np.full((self.H, self.W, 3), 70, np.uint8)
        cv2.line(bgr, (120, 290), (180, 120), (235, 235, 235), 5)      # the real line
        cv2.line(bgr, (60, 200), (340, 202), (235, 235, 235), 5)       # a crosswalk bar
        for y in (280, 170, 130):                                      # a third painted
            cv2.line(bgr, (250, y), (250, y - 14), (235, 235, 235), 5)
        pics = [Image.fromarray(bgr[:, :, ::-1].copy()),
                Image.fromarray(np.full((self.H, self.W, 3), 70, np.uint8))]
        frames = [{"index": i, "name": "f%d.png" % i, "width": self.W, "height": self.H,
                   "load": (lambda p=p: p)} for i, p in enumerate(pics)]
        base = np.full((self.H, self.W), 2, np.uint8)                  # building
        base[100:] = d11.ROAD
        base[20:32, 200:210] = d11.LIGHT                               # a second light
        base[22:42, 301:311] = d11.LIGHT                               # the detector's own
        base[40:60, 120:140] = d11.SIGN                                # both models
        base[40:60, 160:180] = d11.SIGN                                # this model only
        other = base.copy()
        other[40:60, 160:180] = 2

        def reader(m):
            return lambda im: cv2.resize(m, im.size, interpolation=cv2.INTER_NEAREST)
        seen = {}

        def lane(fr, label_map, a):
            return [ck.polyline(1, 0, p) for p in (
                [(120, 290), (150, 205), (180, 120)], [(60, 201), (200, 201), (340, 202)],
                [(300, 290), (280, 110)], [(250, 290), (250, 110)])], {}

        def area(fr, label_map, a):
            return [ck.polygon(demo.PROBE["area/direct"], 0,
                               [(40, 299), (360, 299), (300, 100), (100, 100)])], {}

        def bbox(fr, label_map, a):
            seen["wanted"] = set(a.wanted)
            return [ck.rectangle(demo.PROBE["traffic_light"], 0, 300, 20, 312, 44),
                    ck.rectangle(demo.PROBE["traffic sign"], 0, 50, 30, 70, 50)], {}
        return d11, frames, reader(base), reader(other), \
            {"lane": lane, "drivable": area, "bbox": bbox}, seen

    def run_demo(self, scene=True, bonnet=0.0, areas=None):
        import contextlib
        import io
        from unittest import mock
        d11, frames, sem_fn, judge_fn, fakes, seen = self.build()
        if areas is not None:
            fakes["drivable"] = lambda fr, label_map, a: (areas, {})
        with mock.patch.dict(an.ADAPTERS, fakes), \
                mock.patch.object(d11, "load_scene", lambda model=None: sem_fn), \
                mock.patch.object(d11, "load_judge", lambda *a: judge_fn), \
                contextlib.redirect_stderr(io.StringIO()):
            rows = d11.run_adapters(frames, bonnet=bonnet, scene=scene)
        return d11, frames, rows, seen

    def of(self, rows, frame, label):
        return [r for r in rows if r[0] == frame and r[1] == label]

    def test_the_detector_is_asked_for_both_spellings(self):
        _, _, _, seen = self.run_demo()
        self.assertIn("traffic_light", seen["wanted"])
        self.assertIn("traffic light", seen["wanted"])

    def test_lanes_are_checked_and_only_real_ones_compete_for_position(self):
        d11, frames, rows, _ = self.run_demo()
        lanes = self.of(rows, 0, "lane")
        self.assertEqual(len(lanes), 2)
        real = [r for r in lanes if "WEAK" not in r[4]][0]
        weak = [r for r in lanes if "WEAK" in r[4]][0]
        self.assertEqual((real[2]["position"], real[2]["color"]), ("L1", "white"))
        self.assertEqual(weak[2]["position"], "other")
        self.assertEqual(sorted(d[1] for d in rows.dropped), ["cross", "nopaint"])
        self.assertTrue(all(d[0] == 0 for d in rows.dropped))

    def test_lights_and_signs_come_from_both_sources_without_duplicates(self):
        d11, frames, rows, _ = self.run_demo()
        lights = self.of(rows, 0, "traffic_light")
        signs = self.of(rows, 0, "traffic_sign")
        self.assertEqual(len(lights), 2)                 # detector's + one new, no double
        self.assertEqual(sum(r[4].startswith("detector box") for r in lights), 1)
        self.assertEqual(len(signs), 2)                  # detector's + the confirmed one
        self.assertEqual(sum("confirmed by a second" in r[4] for r in signs), 1)
        # the fake scene is the same on both frames, so each has the one sign
        # that only one model saw
        self.assertEqual(sorted(h[0] for h in rows.hints), [0, 1])
        self.assertIn("x=170", rows.hints[0][1])

    def test_a_frame_with_no_area_gets_the_segmenters_road_and_says_so(self):
        d11, frames, rows, _ = self.run_demo()
        areas = self.of(rows, 1, "drivable")
        self.assertEqual(len(areas), 1)
        self.assertEqual(areas[0][4], d11.FALLBACK_NOTE)
        self.assertEqual(areas[0][2], {"area_type": "direct"})
        self.assertNotEqual(self.of(rows, 0, "drivable")[0][4], d11.FALLBACK_NOTE)

    def test_no_scene_is_the_earlier_behaviour(self):
        d11, frames, rows, _ = self.run_demo(scene=False)
        self.assertEqual(len(self.of(rows, 0, "lane")), 4)       # nothing checked
        self.assertEqual((rows.dropped, rows.hints), ([], []))
        self.assertEqual(len(self.of(rows, 0, "traffic_light")), 1)
        self.assertEqual(len(self.of(rows, 0, "traffic_sign")), 1)
        self.assertEqual(self.of(rows, 1, "drivable"), [])

    def test_coverage_and_report_say_what_was_rejected_and_not_drawn(self):
        import os
        import tempfile
        d11, frames, rows, _ = self.run_demo()
        gaps = "; ".join(d11.coverage(frames, rows)[0][3])
        self.assertIn("1 lane line(s) with weak paint evidence", gaps)
        self.assertIn("2 line(s) from the lane model rejected (cross, nopaint)", gaps)
        self.assertIn("crosswalk may need drawing by hand", gaps)
        self.assertIn("1 possible sign(s) seen by one model only", gaps)
        with tempfile.TemporaryDirectory() as d:
            path = d11.write_report(os.path.join(d, "r.md"), rows, d11.summary(rows),
                                    d11.coverage(frames, rows))
            text = open(path, encoding="utf-8").read()
        self.assertIn("## Seen but not drawn", text)
        self.assertIn("## Lines the lane model drew that were rejected", text)

    def test_only_a_region_the_bonnet_cut_mostly_removed_is_a_sliver(self):
        import demo
        lab = demo.PROBE["area/direct"]
        areas = [ck.polygon(lab, 0, [(40, 240), (360, 240), (300, 100), (100, 100)]),
                 ck.polygon(lab, 0, [(50, 270), (350, 270), (350, 299), (50, 299)]),   # under the cut
                 ck.polygon(lab, 0, [(180, 150), (200, 150), (200, 165), (180, 165)])]  # small, untouched
        d11, frames, rows, _ = self.run_demo(scene=False, bonnet=0.12, areas=areas)
        kept = self.of(rows, 0, "drivable")
        self.assertEqual(len(kept), 2)
        ys = [max(p for p in r[3]["points"][1::2]) for r in kept]
        self.assertEqual(sorted(round(y) for y in ys), [165, 240])

    def test_lamp_colours(self):
        import cv2
        import demo_day11 as d11

        def box(base, patch=None, share=0.1):
            hsv = np.zeros((40, 20, 3), np.uint8)
            hsv[:] = base
            if patch is not None:
                hsv[:int(40 * share)] = patch
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), [0, 0, 20, 40]
        dark = (0, 0, 40)
        self.assertEqual(d11.lamp_colour(*box(dark, (106, 220, 250))), "green")   # LED green
        self.assertEqual(d11.lamp_colour(*box(dark, (60, 220, 250))), "green")
        self.assertEqual(d11.lamp_colour(*box(dark, (175, 220, 250))), "red")
        self.assertEqual(d11.lamp_colour(*box(dark, (22, 220, 250))), "yellow")   # a lamp
        self.assertEqual(d11.lamp_colour(*box((20, 200, 190))), "unknown")       # a housing
        self.assertEqual(d11.lamp_colour(*box(dark)), "unknown")


class Day11Page(unittest.TestCase):
    """demo_day11_ui: who may talk to the page's server, and what it will read.

    Reviewed before the file was first published, 2026-11-20. The server
    listens on 127.0.0.1, which keeps other machines out and does nothing
    about another site's page open in the same browser. Two holes were found:
    any page could send it a blind POST (run, upload, push), and the run
    request's folder names went into a path unchecked.
    """

    def test_only_a_local_host_header_and_a_json_post_pass(self):
        import demo_day11_ui as ui
        for host in ("127.0.0.1:8711", "localhost:8711", "LOCALHOST", "[::1]:8711",
                     "127.0.0.1"):
            self.assertTrue(ui.from_this_page(host), host)
            self.assertTrue(ui.from_this_page(host, "application/json; charset=utf-8"), host)
        for host in ("evil.example:8711", "127.0.0.1.evil.example", "", None,
                     "localhost.evil.example:80"):
            self.assertFalse(ui.from_this_page(host), host)
            self.assertFalse(ui.from_this_page(host, "application/json"), host)
        # all a form or a no-cors fetch from another site can send
        for ctype in ("text/plain", "application/x-www-form-urlencoded",
                      "multipart/form-data", ""):
            self.assertFalse(ui.from_this_page("127.0.0.1:8711", ctype), ctype)

    def test_only_listed_image_sets_are_accepted(self):
        import demo_day11_ui as ui
        known = {"day11lot", "mylot"}
        self.assertEqual(ui.known_sets(["mylot"], known), (["mylot"], []))
        self.assertEqual(ui.known_sets(None, known), (["day11lot"], []))
        for bad in ("../..", "..", "mylot/../..", "C:/Users", "/etc", "mylot/"):
            self.assertEqual(ui.known_sets([bad], known)[1], [bad])

    def call(self, method, path, headers, body=b"{}"):
        """One request through the real handler, with no socket anywhere."""
        import io
        import demo_day11_ui as ui
        h = ui.Handler.__new__(ui.Handler)
        h.path, h.headers = path, headers
        h.rfile, h.wfile = io.BytesIO(body), io.BytesIO()
        h.request_version, h.requestline, h.command = "HTTP/1.1", "", method
        h.client_address = ("127.0.0.1", 0)
        getattr(h, "do_" + method)()
        sent = h.wfile.getvalue()
        return int(sent.split(b"\r\n", 1)[0].split()[1]), sent

    def test_the_server_refuses_another_sites_requests_before_acting(self):
        import threading
        from unittest import mock
        import demo_day11_ui as ui
        started = []
        good = {"Host": "127.0.0.1:8711", "Content-Type": "application/json",
                "Content-Length": "2"}

        def thread(*a, **k):
            started.append(k.get("target"))
            return mock.Mock()
        with mock.patch.object(threading, "Thread", thread), \
                mock.patch.object(ui, "save_upload",
                                  lambda *a: started.append("upload") or {}), \
                mock.patch.object(ui, "folders",
                                  lambda: [{"name": "day11lot", "images": 5}]), \
                mock.patch.dict(ui.CFG, {"token": "t"}), \
                mock.patch.dict(ui.STATE, {"status": "idle"}):
            plain = dict(good, **{"Content-Type": "text/plain"})
            # another site's blind POST: the wrong content type
            for path in ("/api/run", "/api/upload", "/api/push"):
                self.assertEqual(self.call("POST", path, plain)[0], 403, path)
            # a rebound domain: the right content type, the wrong Host
            rebound = dict(good, Host="evil.example:8711")
            for path in ("/api/run", "/api/upload", "/api/push"):
                self.assertEqual(self.call("POST", path, rebound)[0], 403, path)
            self.assertEqual(self.call("GET", "/api/state",
                                       {"Host": "evil.example:8711"})[0], 403)
            self.assertEqual(started, [])                # nothing ran or was written

            body = b'{"folders": ["../.."]}'
            code, sent = self.call("POST", "/api/run",
                                   dict(good, **{"Content-Length": str(len(body))}), body)
            self.assertEqual(code, 400)
            self.assertIn(b"no such image set", sent)
            self.assertEqual(started, [])

            # and the page's own requests go through
            body = b'{"folders": ["day11lot"]}'
            code, _ = self.call("POST", "/api/run",
                                dict(good, **{"Content-Length": str(len(body))}), body)
            self.assertEqual((code, started), (200, [ui.do_run]))
            self.assertEqual(self.call("POST", "/api/upload", good)[0], 200)
            self.assertEqual(self.call("POST", "/api/push", good)[0], 200)
            self.assertEqual(started, [ui.do_run, "upload", ui.do_push])
            self.assertEqual(self.call("GET", "/api/state",
                                       {"Host": "127.0.0.1:8711"})[0], 200)


class LocalImages(unittest.TestCase):
    """ck.local_frames and ck.open_rgb: what real folders do to a run.

    Each case was a failure on 2026-11-21: a missing folder and a broken file
    ended the run in a traceback, an empty folder reported success, a 16-bit
    picture came through white, and a phone photo was read lying on its side.
    """

    def folder(self):
        import shutil
        import tempfile
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        return d

    def picture(self, w=40, h=20):
        from PIL import Image
        arr = np.zeros((h, w, 3), np.uint8)
        arr[:, :w // 2] = (200, 30, 30)                  # the left half is red
        return Image.fromarray(arr)

    def test_a_missing_or_empty_folder_is_one_clear_error(self):
        import os
        d = self.folder()
        with self.assertRaises(ck.BadInput) as e:
            ck.local_frames(os.path.join(d, "nope"))
        self.assertIn("no such folder", str(e.exception))
        open(os.path.join(d, "notes.txt"), "w").close()
        with self.assertRaises(ck.BadInput) as e:
            ck.local_frames(d)
        self.assertIn("no images", str(e.exception))
        # a page or a guided prompt catches Exception; SystemExit would slip past
        self.assertTrue(issubclass(ck.BadInput, ValueError))
        self.assertFalse(issubclass(ck.BadInput, SystemExit))

    def test_a_broken_file_is_skipped_named_and_the_rest_renumbered(self):
        import contextlib
        import io
        import os
        d = self.folder()
        self.picture().save(os.path.join(d, "a.png"))
        open(os.path.join(d, "b.png"), "wb").close()                 # zero bytes
        with open(os.path.join(d, "c.jpg"), "wb") as fh:
            fh.write(b"not a jpeg at all")
        self.picture().save(os.path.join(d, "d.png"))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            frames = ck.local_frames(d)
        self.assertEqual([(f["index"], f["name"]) for f in frames],
                         [(0, "a.png"), (1, "d.png")])
        self.assertIn("skipped 2 file(s)", err.getvalue())
        self.assertIn("b.png", err.getvalue())
        self.assertIn("c.jpg", err.getvalue())
        self.assertEqual(frames[1]["load"]().size, (40, 20))

    def test_a_file_cut_short_is_caught_before_any_model_runs(self):
        import contextlib
        import io
        import os
        from PIL import Image, ImageFile
        self.assertFalse(ImageFile.LOAD_TRUNCATED_IMAGES)    # the default this relies on
        d = self.folder()
        noise = Image.fromarray(np.random.default_rng(7).integers(
            0, 255, (120, 120, 3), dtype=np.uint8))
        noise.save(os.path.join(d, "whole.png"))
        for name, kind in (("half.jpg", "JPEG"), ("half.png", "PNG")):
            buf = io.BytesIO()
            noise.save(buf, format=kind)
            with open(os.path.join(d, name), "wb") as fh:
                fh.write(buf.getvalue()[:len(buf.getvalue()) // 2])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            frames = ck.local_frames(d)
        self.assertEqual([f["name"] for f in frames], ["whole.png"])
        self.assertIn("half.jpg", err.getvalue())
        self.assertIn("half.png", err.getvalue())

    def test_a_folder_of_only_broken_files_is_an_error(self):
        import contextlib
        import io
        import os
        d = self.folder()
        open(os.path.join(d, "b.png"), "wb").close()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(ck.BadInput) as e:
            ck.local_frames(d)
        self.assertIn("could be read", str(e.exception))

    def test_frames_come_back_in_name_order_each_with_its_own_picture(self):
        import os
        d = self.folder()
        for i in range(12):
            self.picture(10 + i, 8).save(os.path.join(d, "f%02d.png" % i))
        frames = ck.local_frames(d)
        self.assertEqual([f["name"] for f in frames], ["f%02d.png" % i for i in range(12)])
        self.assertEqual([f["index"] for f in frames], list(range(12)))
        self.assertEqual([f["width"] for f in frames], [10 + i for i in range(12)])
        self.assertEqual([f["load"]().size for f in frames], [(10 + i, 8) for i in range(12)])

    def test_a_capital_letter_extension_counts_as_an_image(self):
        import os
        d = self.folder()
        self.picture().save(os.path.join(d, "IMG_0001.JPG"))         # what cameras write
        self.picture().save(os.path.join(d, "scan.Png"))
        self.assertEqual([f["name"] for f in ck.local_frames(d)],
                         ["IMG_0001.JPG", "scan.Png"])

    def test_a_folder_is_checked_on_several_threads(self):
        import os
        import threading
        import time
        from unittest import mock
        d = self.folder()
        for i in range(8):
            self.picture().save(os.path.join(d, "f%d.png" % i))
        seen, real = set(), ck._probe

        def spy(path):
            seen.add(threading.get_ident())
            time.sleep(0.02)                 # long enough that one thread cannot take them all
            return real(path)
        with mock.patch.object(ck, "_probe", spy):
            frames = ck.local_frames(d)
        self.assertEqual(len(frames), 8)
        self.assertTrue(2 <= len(seen) <= 4, seen)       # four at most: each holds a picture

    def test_a_sideways_phone_photo_is_read_upright(self):
        import os
        from PIL import Image
        d = self.folder()
        stored = self.picture(40, 20).rotate(90, expand=True)        # 20 wide, 40 tall
        exif = Image.Exif()
        exif[0x0112] = 6                                 # "turn 90 clockwise to view"
        stored.save(os.path.join(d, "phone.jpg"), exif=exif, quality=95)
        f = ck.local_frames(d)[0]
        self.assertEqual((f["width"], f["height"]), (40, 20))
        px = np.array(f["load"]())
        self.assertEqual(px.shape, (20, 40, 3))
        self.assertGreater(int(px[10, 5, 0]), 150)       # red is on the left again
        self.assertLess(int(px[10, 35, 0]), 60)

    def test_the_size_listed_is_the_size_loaded_whichever_way_up(self):
        import os
        from PIL import Image
        d = self.folder()
        for o in range(1, 9):
            exif = Image.Exif()
            exif[0x0112] = o
            self.picture(40, 20).save(os.path.join(d, "o%d.jpg" % o), exif=exif)
        frames = ck.local_frames(d)
        self.assertEqual(len(frames), 8)
        for o, f in zip(range(1, 9), frames):
            want = (40, 20) if o <= 4 else (20, 40)      # 5 to 8 lie on their side
            self.assertEqual((f["width"], f["height"]), want, o)
            self.assertEqual(f["load"]().size, want, o)

    def test_a_sixteen_bit_picture_keeps_its_picture(self):
        import os
        from PIL import Image
        d = self.folder()
        ramp = np.tile(np.linspace(0, 65535, 64).astype(np.uint16), (8, 1))
        Image.fromarray(ramp).save(os.path.join(d, "deep.png"))
        px = np.array(ck.open_rgb(os.path.join(d, "deep.png")))
        self.assertEqual(px.shape, (8, 64, 3))
        self.assertLess(int(px[0, 0, 0]), 5)
        self.assertGreater(int(px[0, 63, 0]), 250)
        self.assertTrue(100 < int(px[0, 32, 0]) < 160)   # mid-grey, not clipped to white
        # ten bits in a sixteen-bit file: stretched to its own white, and rounded
        Image.fromarray(np.array([[0, 512, 1023]], np.uint16)).save(os.path.join(d, "ten.png"))
        ten = np.array(ck.open_rgb(os.path.join(d, "ten.png")))[0, :, 0].tolist()
        self.assertEqual(ten, [0, 128, 255])

    def test_grey_alpha_and_palette_pictures_come_back_rgb(self):
        import os
        d = self.folder()
        for mode in ("L", "RGBA", "P"):
            path = os.path.join(d, "%s.png" % mode)
            self.picture().convert(mode).save(path)
            got = ck.open_rgb(path)
            self.assertEqual((got.mode, got.size), ("RGB", (40, 20)), mode)

    def test_a_name_the_console_cannot_encode_no_longer_ends_the_run(self):
        import io
        strict = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
        with self.assertRaises(UnicodeEncodeError):
            strict.write("\u1ea3nh.png")
            strict.flush()
        safe = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
        ck.safe_console([safe])
        safe.write("\u1ea3nh.png")
        safe.flush()
        self.assertEqual(safe.buffer.getvalue(), b"\\u1ea3nh.png")
        ck.safe_console([object()])                      # cannot be reconfigured: left alone

    def _bbox_run(self, folder):
        """The command line on a folder with a stand-in detector; what it saw."""
        import contextlib
        import io
        from unittest import mock
        got, err = [], io.StringIO()

        def fake(frames, label_map, a):
            got.extend(f["name"] for f in frames)
            return [ck.rectangle(label_map["car"], f["index"], 2, 2, 20, 15)
                    for f in frames], {"car": len(frames)}
        with mock.patch.dict(an.ADAPTERS, {"bbox": fake}), contextlib.redirect_stderr(err):
            an.main(["--task", "bbox", "--images", folder, "--model", "yolo11n.pt",
                     "--ensemble", "", "--dry-run"])
        return got, err.getvalue()

    def test_the_command_line_says_it_in_one_line(self):
        import os
        d = self.folder()
        with self.assertRaises(SystemExit) as e:
            self._bbox_run(os.path.join(d, "nope"))
        self.assertIn("no such folder", str(e.exception.code))
        with self.assertRaises(SystemExit) as e:
            self._bbox_run(d)
        self.assertIn("no images", str(e.exception.code))

    def test_the_command_line_carries_on_past_a_broken_file(self):
        import os
        d = self.folder()
        self.picture().save(os.path.join(d, "a.png"))
        open(os.path.join(d, "b.png"), "wb").close()
        self.picture().save(os.path.join(d, "c.png"))
        got, said = self._bbox_run(d)
        self.assertEqual(got, ["a.png", "c.png"])
        self.assertIn("b.png", said)

    def test_the_day11_demo_says_it_in_one_line_too(self):
        import sys
        from unittest import mock
        import demo_day11 as d11
        with mock.patch.object(sys, "argv", ["demo_day11.py", "--folder", "no-such-set"]):
            with self.assertRaises(SystemExit) as e:
                d11.main()
        self.assertIn("no such folder", str(e.exception.code))

    def test_the_command_line_makes_the_console_safe_first(self):
        import os
        from unittest import mock
        d = self.folder()
        with mock.patch.object(ck, "safe_console") as made_safe:
            with self.assertRaises(SystemExit):
                self._bbox_run(os.path.join(d, "nope"))
        self.assertEqual(made_safe.call_count, 1)

    def test_the_day11_demo_prints_a_name_the_console_cannot_encode(self):
        # The demo prints photo names to stdout, which is cp1252 and strict
        # when piped on Windows. The main command line prints them to stderr.
        import io
        import os
        import sys
        from unittest import mock
        import demo
        import demo_day11 as d11
        root = self.folder()
        os.makedirs(os.path.join(root, "set"))
        self.picture().save(os.path.join(root, "set", "\u1ea3nh.png"))
        piped = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
        with mock.patch.object(demo, "FIX", root), \
                mock.patch.object(d11, "run_adapters", return_value=d11.Rows()), \
                mock.patch.object(d11, "render", return_value=[]), \
                mock.patch.object(sys, "argv", ["demo_day11.py", "--folder", "set"]), \
                mock.patch.object(sys, "stdout", piped):
            self.assertEqual(d11.main(), 0)
        piped.flush()
        self.assertIn(b"\\u1ea3nh.png", piped.buffer.getvalue())

    def test_the_guided_mode_asks_again_and_says_why(self):
        import os
        import guide
        empty, good = self.folder(), self.folder()
        self.picture().save(os.path.join(good, "a.png"))
        answers = iter([os.path.join(empty, "nope"), empty, good])
        said = []
        self.assertEqual(guide.ask_folder(lambda q: next(answers), said.append), good)
        self.assertEqual(len(said), 2)
        self.assertIn("no such folder", said[0])
        self.assertIn("no images", said[1])


class FirstRun(unittest.TestCase):
    """What a bare command does for someone who has typed nothing but a task.

    Three of them failed on 2026-11-21. `--task bbox` was refused, because its
    default weights needed --trust-weights. `--task face` and `--task hand` on
    a local folder loaded their model and then asked for a label only a job
    can hold. And a hand run printed 24 lines of MediaPipe's own chatter
    around 14 of its own.
    """

    # Copied from real runs on mediapipe 1.2.3, cut short on the right.
    NOISE = [
        b"INFO: [environment.cc:36] Creating LiteRT environment with options\n",
        b"INFO: [accelerator_registry.cc:54] RegisterAccelerator: ptr=000001AEFFD5C570, name=CpuAccelerator\n",
        b"INFO: [cpu_registry.cc:75] XNNPACK CPU accelerator registered.\n",
        b"INFO: [compiled_model.cc:1022] Flatbuffer model initialized directly from incoming litert model.\n",
        b"INFO: Created TensorFlow Lite XNNPACK delegate for CPU.\n",
        b"WARNING: Logging before InitGoogle() is written to STDERR\n",
        b"W0000 00:00:1795197172.525219   24564 inference_runner_litert.cc:1433] Input tensor memory is not aligned\n",
        b"W0000 00:00:1795197172.545220   37004 landmark_projection_calculator.cc:81] Using NORM_RECT without\n",
        b"W0000 00:00:1795197170.663090   32028 face_landmarker_graph.cc:181] Sets FaceBlendshapesGraph acceleration\n",
        b"W0000 00:00:1795197170.668104   37800 inference_feedback_manager.cc:121] Feedback manager requires a model\n",
        b"INFO: [accelerator_registry.cc:43] DestroyAccelerator: ptr=000001AEFFD5C570, name=CpuAccelerator\n",
    ]
    # Made up, each one a line that must never be swallowed.
    REAL = [
        b"E0000 00:00:1795197172.500000   24564 calculator_graph.cc:900] the graph could not start\n",
        b"W0000 00:00:1795197172.500000   24564 some_other_file.cc:12] a warning this tool has not seen\n",
        b"INFO: a line of no known shape\n",
        b"  frame   0  a.png   1 face\n",
        b"F0000 00:00:1795197172.500000   24564 inference_runner_litert.cc:1] fatal, from a file on the list\n",
    ]

    def folder(self):
        import os
        import shutil
        import tempfile
        from PIL import Image
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        Image.fromarray(np.zeros((20, 40, 3), np.uint8)).save(os.path.join(d, "a.png"))
        return d

    def run_cli(self, argv, task):
        """The real command line with a stand-in adapter: what the adapter was
        handed, and what was said on stderr."""
        import contextlib
        import io
        from unittest import mock
        seen, err = {}, io.StringIO()

        def fake(frames, label_map, a):
            seen.update(labels=set(label_map), model=a.model, ensemble=list(a.ensemble),
                        trust=a.trust_weights)
            return [], {}
        with mock.patch.dict(an.ADAPTERS, {task: fake}), contextlib.redirect_stderr(err):
            an.main(argv)
        return seen, err.getvalue()

    @staticmethod
    def fd2(fn):
        """Run fn with descriptor 2 pointed at a file. What reached it, as bytes."""
        import os
        import sys
        import tempfile
        sys.stderr.flush()
        saved = os.dup(2)
        with tempfile.TemporaryFile() as tmp:
            os.dup2(tmp.fileno(), 2)
            try:
                fn()
            finally:
                sys.stderr.flush()
                os.dup2(saved, 2)
                os.close(saved)
            tmp.seek(0)
            return tmp.read()

    # ------------------------------------------------------------- bbox

    def test_a_bare_bbox_run_is_no_longer_refused(self):
        seen, _ = self.run_cli(["--task", "bbox", "--images", self.folder(), "--dry-run"],
                               "bbox")
        self.assertEqual((seen["model"], seen["ensemble"], seen["trust"]),
                         ("yolo11s.pt", ["yolo11n.pt"], False))

    def test_every_way_of_starting_a_bbox_run_gets_a_judge(self):
        # Measured 2026-11-22: `--model yolo11s.pt`, which the guided mode
        # recommended, ran with no judge at all, because yolo11s was the only
        # judge the registry listed and a model does not judge itself.
        d = self.folder()
        opt_in = an.load_registry()["bbox"]["opt_in_model"]

        def pair(*flags):
            seen, _ = self.run_cli(["--task", "bbox", "--images", d, "--dry-run"]
                                   + list(flags), "bbox")
            return seen["model"], seen["ensemble"]
        self.assertEqual(pair(), ("yolo11s.pt", ["yolo11n.pt"]))
        self.assertEqual(pair("--model", "yolo11s.pt"), ("yolo11s.pt", ["yolo11n.pt"]))
        self.assertEqual(pair("--model", "yolo11n.pt"), ("yolo11n.pt", ["yolo11s.pt"]))
        self.assertEqual(pair("--model", opt_in, "--trust-weights"), (opt_in, ["yolo11s.pt"]))
        # asked for explicitly, the ensemble is what was asked for, nothing included
        self.assertEqual(pair("--ensemble", ""), ("yolo11s.pt", []))
        self.assertEqual(pair("--ensemble", "a.pt,b.pt"), ("yolo11s.pt", ["a.pt", "b.pt"]))

    def test_no_default_is_a_pickle_from_an_untrusted_publisher(self):
        reg = an.load_registry()
        for name, t in reg.items():
            for m in [t["default_model"]] + list(t.get("judges") or []):
                if m and an.needs_trust(m):
                    # the ones that remain are flatbuffers, which run no code on load
                    self.assertIn(".tflite", m, "%s defaults to %s" % (name, m))
        self.assertTrue(an.needs_trust(reg["bbox"]["opt_in_model"]))
        self.assertIn(reg["bbox"]["opt_in_model"], reg["bbox"]["alternatives"])

    def test_which_weights_need_trust(self):
        here = an.HERE.replace("\\", "/") + "/tasks.json"       # a real file with a slash
        for m in ("dronefreak/bdd100k-yolo11m", "Someone/weights"):
            self.assertTrue(an.needs_trust(m), m)
        for m in ("yolo11n.pt", "ultralytics/assets", "Facebook/mask2former",
                  "mediapipe face_landmarker", "someone/best.pt", here,
                  "models/not_here.onnx", "models/not_here.pth", "models/not_here.tflite"):
            self.assertFalse(an.needs_trust(m), m)

    def test_untrusted_weights_are_refused_before_the_network_and_shown_the_way_out(self):
        import contextlib
        import io
        from unittest import mock
        err = io.StringIO()
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network")), \
                contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as e:
                an.resolve_weights("dronefreak/bdd100k-yolo11m")
            self.assertEqual(e.exception.code, 2)
            # typed consent is what lets the same id through to the network
            with self.assertRaises(AssertionError):
                an.resolve_weights("dronefreak/bdd100k-yolo11m", True)
        self.assertIn("REFUSED", err.getvalue())
        self.assertIn("leave the model flag out", err.getvalue())

    def test_trust_weights_with_nothing_to_trust_says_so(self):
        import types
        bbox = an.load_registry()["bbox"]

        def args(**kw):
            base = dict(model="yolo11n.pt", ensemble=["yolo11s.pt"], trust_weights=True,
                        corroborate_model="yolo11s.pt", head_model="yolo11n-pose.pt")
            base.update(kw)
            return types.SimpleNamespace(**base)
        note = an.idle_trust_note(args(), bbox)
        self.assertIn("nothing to act on", note)
        self.assertIn("--model dronefreak/bdd100k-yolo11m --trust-weights", note)
        for quiet in (args(trust_weights=False), args(model="dronefreak/bdd100k-yolo11m"),
                      args(ensemble=["someone/judge"]), args(head_model="someone/heads"),
                      args(corroborate_model="someone/voucher")):
            self.assertIsNone(an.idle_trust_note(quiet, bbox))
        plain = an.idle_trust_note(args(), {"default_model": "m"})
        self.assertIn("nothing to act on", plain)
        self.assertNotIn("--model", plain)

    def test_the_command_line_prints_that_note_only_when_it_applies(self):
        d = self.folder()
        _, said = self.run_cli(["--task", "bbox", "--images", d, "--trust-weights",
                                "--dry-run"], "bbox")
        self.assertIn("--trust-weights has nothing to act on", said)
        _, said = self.run_cli(["--task", "bbox", "--images", d, "--dry-run"], "bbox")
        self.assertNotIn("nothing to act on", said)
        seen, said = self.run_cli(["--task", "bbox", "--images", d, "--dry-run",
                                   "--trust-weights", "--model",
                                   "dronefreak/bdd100k-yolo11m"], "bbox")
        self.assertNotIn("nothing to act on", said)
        self.assertEqual((seen["model"], seen["trust"]), ("dronefreak/bdd100k-yolo11m", True))

    def test_the_list_of_tasks_shows_the_opt_in(self):
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            an.print_registry(an.load_registry())
        self.assertIn("OPT-IN: --model dronefreak/bdd100k-yolo11m --trust-weights",
                      out.getvalue())
        self.assertRegex(out.getvalue(), r"bbox +rectangle +working +yolo11s\.pt")

    def test_the_guide_names_the_opt_in_model_when_it_is_chosen(self):
        import guide
        opt_in = an.load_registry()["bbox"]["opt_in_model"]

        def flags(*answers):
            it = iter(answers)
            return guide.task_flags("bbox", [], True, lambda q: next(it), lambda s: None)
        default = an.load_registry()["bbox"]["default_model"]
        self.assertEqual(flags(""), ["--model", default])
        self.assertEqual(flags("2", "n"), ["--model", default])
        self.assertEqual(flags("2", "y"), ["--model", opt_in, "--trust-weights"])
        # what the guide calls recommended is the default, and a judge checks it
        seen, _ = self.run_cli(["--task", "bbox", "--images", self.folder(), "--dry-run"]
                               + flags(""), "bbox")
        self.assertEqual((seen["model"], seen["ensemble"]), ("yolo11s.pt", ["yolo11n.pt"]))
        asked = []
        guide.task_flags("bbox", [], True, lambda q: "", asked.append)
        self.assertIn("yolo11s, on this computer (recommended)", "\n".join(asked))
        # and the real command line takes those flags as they are
        seen, said = self.run_cli(["--task", "bbox", "--images", self.folder(), "--dry-run"]
                                  + flags("2", "y"), "bbox")
        self.assertEqual((seen["model"], seen["trust"]), (opt_in, True))
        self.assertNotIn("nothing to act on", said)

    def _bbox_with(self, found, wanted=None):
        """adapter_bbox on one blank frame, with a stand-in detector that knows
        car, banana and kite and reports the class numbers in `found`."""
        import contextlib
        import io
        import sys
        import types
        from unittest import mock

        class Box:
            def __init__(self, cls):
                self.cls, self.xyxy, self.conf = cls, [[10, 10, 50, 40]], 0.9

        class Yolo:
            names = {0: "car", 1: "banana", 2: "kite"}

            def __init__(self, weights):
                pass

            def predict(self, img, conf=0.25, verbose=False):
                return [types.SimpleNamespace(boxes=[Box(c) for c in found])]

        ul = types.ModuleType("ultralytics")
        ul.YOLO = Yolo
        a = types.SimpleNamespace(model="m.pt", trust_weights=False, ensemble=[],
                                  wanted=wanted, conf=0.25, iou_match=0.5, min_agreement=0.0)
        frames = [{"index": 0, "name": "stub.png", "width": 160, "height": 100,
                   "load": lambda: np.zeros((100, 160, 3), np.uint8)}]
        err = io.StringIO()
        with mock.patch.dict(sys.modules, {"ultralytics": ul}), \
                mock.patch.object(an, "resolve_weights", lambda w, t: w), \
                contextlib.redirect_stderr(err):
            shapes, _ = an.adapter_bbox(frames, {"car": 1}, a)
        return shapes, err.getvalue()

    def test_what_was_dropped_for_want_of_a_label_is_counted_not_listed(self):
        self.assertIsNone(an.dropped_note({}))
        self.assertEqual(
            an.dropped_note({"bench": 2, "kite": 5, "apple": 2}),
            "note: 9 detection(s) of a class with no label here were dropped: "
            "kite 5, apple 2, bench 2")
        shapes, said = self._bbox_with([0, 1, 1])
        self.assertEqual(len(shapes), 1)
        self.assertIn("2 detection(s) of a class with no label here were dropped: banana 2",
                      said)
        self.assertNotIn("kite", said)                   # known to the model, never seen
        # nothing lost, nothing said; and --classes is a choice, not a loss
        self.assertNotIn("dropped", self._bbox_with([0, 0])[1])
        self.assertNotIn("dropped", self._bbox_with([0, 1], wanted={"car"})[1])

    def test_tracking_counts_them_the_same_way(self):
        import contextlib
        import io
        import sys
        import types
        from unittest import mock

        class Box:
            def __init__(self, cls, tid):
                self.cls, self.id, self.xyxy = cls, tid, [[10, 10, 50, 40]]

        class Yolo:
            names = {0: "car", 1: "banana"}

            def __init__(self, weights):
                pass

            def track(self, img, **kw):
                return [types.SimpleNamespace(boxes=[Box(1, 7), Box(1, 8)])]

        ul = types.ModuleType("ultralytics")
        ul.YOLO = Yolo
        a = types.SimpleNamespace(model="m.pt", trust_weights=False, wanted=None, conf=0.25,
                                  tracker="bytetrack.yaml", track_gate=2.0, min_track_frames=3)
        frames = [{"index": 0, "name": "stub.png", "width": 160, "height": 100,
                   "load": lambda: np.zeros((100, 160, 3), np.uint8)}]
        err = io.StringIO()
        with mock.patch.dict(sys.modules, {"ultralytics": ul}), \
                mock.patch.object(an, "resolve_weights", lambda w, t: w), \
                contextlib.redirect_stderr(err):
            tracks, _ = an.adapter_tracking(frames, {"car": 1}, a)
        self.assertEqual(tracks, [])
        self.assertIn("2 detection(s) of a class with no label here were dropped: banana 2",
                      err.getvalue())

    # ------------------------------------------------------ face and hand

    def test_face_hand_and_pose_have_their_label_on_a_local_folder(self):
        d = self.folder()
        for task, want in (("face", "face"), ("hand", "hand"), ("pose", "person")):
            seen, _ = self.run_cli(["--task", task, "--images", d, "--dry-run"], task)
            self.assertIn(want, seen["labels"], task)
        seen, _ = self.run_cli(["--task", "face", "--images", d, "--point-label", "driver",
                                "--dry-run"], "face")
        self.assertIn("driver", seen["labels"])
        self.assertNotIn("face", seen["labels"])
        # a task that writes no keypoints gets none of these
        seen, _ = self.run_cli(["--task", "bbox", "--images", d, "--dry-run"], "bbox")
        self.assertNotIn("face", seen["labels"])

    def test_a_missing_label_is_reported_before_any_model_loads(self):
        import types
        from unittest import mock
        a = types.SimpleNamespace(point_label=None, max_subjects=2, hand_conf=0.3)
        for adapter, name in ((an.adapter_face, "face"), (an.adapter_hand, "hand")):
            with mock.patch.object(an, "_mp_landmarker",
                                   side_effect=AssertionError("the model was loaded first")):
                with self.assertRaises(SystemExit) as e:
                    adapter([], {"car": 1}, a)
            self.assertIn("no label called %r" % name, str(e.exception.code))

    # ------------------------------------------------------ native chatter

    def test_known_chatter_is_dropped_and_everything_else_kept_in_order(self):
        import os
        mixed = []
        for i, line in enumerate(self.NOISE):
            mixed.append(line)
            if i < len(self.REAL):
                mixed.append(self.REAL[i])

        def body():
            with an.quiet_native():
                for line in mixed:
                    os.write(2, line)
            os.write(2, b"after the window\n")
        self.assertEqual(self.fd2(body), b"".join(self.REAL) + b"after the window\n")

    def test_nothing_is_dropped_when_the_block_fails(self):
        import os

        def body():
            try:
                with an.quiet_native():
                    os.write(2, self.NOISE[0] + self.REAL[0])
                    raise ValueError("the model died")
            except ValueError:
                os.write(2, b"caught\n")
        self.assertEqual(self.fd2(body), self.NOISE[0] + self.REAL[0] + b"caught\n")

    def test_the_switch_shows_everything(self):
        import os
        from unittest import mock

        def body():
            with mock.patch.dict(os.environ, {"ANNOTATE_NATIVE_LOG": "1"}):
                with an.quiet_native():
                    os.write(2, self.NOISE[0])
        self.assertEqual(self.fd2(body), self.NOISE[0])

    def test_a_window_inside_a_window_changes_nothing(self):
        import os

        def body():
            with an.quiet_native():
                os.write(2, self.NOISE[0])
                with an.quiet_native():
                    os.write(2, self.REAL[0] + self.NOISE[1])
                os.write(2, self.REAL[1])
            os.write(2, b"after\n")
        self.assertEqual(self.fd2(body), self.REAL[0] + self.REAL[1] + b"after\n")

    def test_without_a_usable_descriptor_the_block_still_runs(self):
        import os
        import sys
        from unittest import mock
        ran = []

        def no_dup():
            with mock.patch.object(os, "dup", side_effect=OSError("no descriptor 2")):
                with an.quiet_native():
                    ran.append("no dup")
                    os.write(2, self.NOISE[0])
        self.assertEqual(self.fd2(no_dup), self.NOISE[0])     # unfiltered, nothing lost

        def no_stderr():
            with mock.patch.object(sys, "stderr", None):      # a windowless host
                with an.quiet_native():
                    ran.append("no stderr")
                    os.write(2, self.NOISE[0] + self.REAL[0])
        self.assertEqual(self.fd2(no_stderr), self.REAL[0])
        self.assertEqual(ran, ["no dup", "no stderr"])

    def test_a_second_thread_waits_for_the_window_to_close(self):
        import os
        import threading
        import time
        inside, release = threading.Event(), threading.Event()

        def first():
            with an.quiet_native():
                inside.set()
                release.wait(5)
                os.write(2, b"first\n")

        def second():
            inside.wait(5)
            with an.quiet_native():
                os.write(2, b"second\n")

        def body():
            a, b = threading.Thread(target=first), threading.Thread(target=second)
            a.start()
            b.start()
            inside.wait(5)
            time.sleep(0.05)                 # the second thread is at the door by now
            release.set()
            a.join()
            b.join()
            os.write(2, b"after\n")
        self.assertEqual(self.fd2(body), b"first\nsecond\nafter\n")

    def test_a_landmarker_is_quiet_on_its_first_call_and_at_its_end(self):
        import os
        noise = b"".join(self.NOISE)
        log = []

        class Det:
            extra = "passed through"

            def detect(self, image):
                log.append("detect")
                os.write(2, noise)           # it chatters every time, to show which calls are covered
                return "result %d" % len(log)

            def close(self):
                log.append("close")
                os.write(2, FirstRun.NOISE[-1])

        def body():
            q = an._Quiet(Det())
            assert q.detect(None) == "result 1"
            os.write(2, b"-- second call --\n")
            assert q.detect(None) == "result 2"
            os.write(2, b"-- closing --\n")
            assert q.extra == "passed through"
            q.close()
            q.close()                        # twice is harmless
            os.write(2, b"-- dropped without a close --\n")
            other = an._Quiet(Det())
            del other
        out = self.fd2(body)
        first, rest = out.split(b"-- second call --\n")
        second, rest = rest.split(b"-- closing --\n")
        closing, finalised = rest.split(b"-- dropped without a close --\n")
        self.assertEqual(first, b"")             # the first call: nothing got through
        self.assertEqual(second, noise)          # later calls are left alone
        self.assertEqual(closing, b"")           # the end is quiet
        self.assertEqual(finalised, b"")         # and so is being garbage collected
        self.assertEqual(log, ["detect", "detect", "close", "close"])
        with self.assertRaises(AttributeError):
            an._Quiet(Det())._no_such_thing
        bare = an._Quiet.__new__(an._Quiet)      # never initialised: it must not recurse
        with self.assertRaises(AttributeError):
            bare._det

    def test_the_lane_and_area_model_is_made_quietly_too(self):
        import os
        import sys
        import types
        from unittest import mock
        made, got = [], []

        class Interpreter:
            def __init__(self, model_path):
                made.append(model_path)
                os.write(2, FirstRun.NOISE[4])
                self.allocated = False

            def allocate_tensors(self):
                os.write(2, FirstRun.NOISE[2])
                self.allocated = True

        pkg = types.ModuleType("ai_edge_litert")
        mod = types.ModuleType("ai_edge_litert.interpreter")
        mod.Interpreter = Interpreter

        def body():
            with mock.patch.dict(sys.modules, {"ai_edge_litert": pkg,
                                               "ai_edge_litert.interpreter": mod}), \
                    mock.patch.object(an, "ensure_litert_model", return_value="twin.tflite"):
                got.append(an._twinlite())
        self.assertEqual(self.fd2(body), b"")
        self.assertEqual(made, ["twin.tflite"])
        self.assertTrue(got[0].allocated)

    def test_a_landmarker_is_made_quietly_and_after_its_model_is_fetched(self):
        import os
        from unittest import mock
        order = []

        def raw(kind, limit, min_conf=None):
            order.append(("made", kind, limit, min_conf))
            os.write(2, b"".join(self.NOISE))
            return "the mediapipe module", object()

        def body():
            with mock.patch.object(an, "ensure_mediapipe_model",
                                   side_effect=lambda k: order.append(("fetched", k))), \
                    mock.patch.object(an, "_mp_landmarker_raw", side_effect=raw):
                mp, det = an._mp_landmarker("face", 2, 0.3)
            order.append((mp, type(det).__name__))
        self.assertEqual(self.fd2(body), b"")
        self.assertEqual(order, [("fetched", "face"), ("made", "face", 2, 0.3),
                                 ("the mediapipe module", "_Quiet")])


class HelpText(unittest.TestCase):
    """--help, for someone who has never seen the tool.

    On 2026-11-21 it was 261 lines: one flat list of 69 flags in the order
    they had been written, two of them with no help at all, under a usage
    block of 29 lines that argparse also printed in front of every error.
    """

    @staticmethod
    def sections(text):
        """Help text -> [(section title, [flags under it])], in printing order."""
        import re
        out = []
        for line in text.splitlines():
            if line and not line.startswith(" ") and line.endswith(":"):
                out.append((line[:-1], []))
            else:
                m = re.match(r"^  (--[a-z][a-z0-9-]*)", line)
                if m and out:
                    out[-1][1].append(m.group(1))
        return out

    @staticmethod
    def entries(text):
        """Help text -> {flag: the lines of its entry}."""
        import re
        out, cur = {}, None
        for line in text.splitlines():
            m = re.match(r"^  (--[a-z][a-z0-9-]*)", line)
            if m:
                cur = out.setdefault(m.group(1), [])
                cur.append(line)
            elif cur is not None and line.startswith("    "):
                cur.append(line)
            else:
                cur = None
        return out

    def full(self):
        return an.build_parser(an.load_registry()).format_help()

    @staticmethod
    def declared():
        """Every --flag build_parser declares, read from its source."""
        import ast
        import inspect
        tree = ast.parse(inspect.getsource(an.build_parser))
        return [n.args[0].value for n in ast.walk(tree)
                if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"
                and n.args and isinstance(n.args[0], ast.Constant)]

    def test_every_flag_says_what_it_does(self):
        import re
        entries = self.entries(self.full())
        # 71 -> 73 on 2026-11-24: lidar3d's --lidar-min-score and --lidar-min-boxes; 74 on 2026-11-25: --lidar-judge; 75: --lidar-review; 76: --allow-nonempty-job.
        # 77 on 2026-12-09: --lidar-bevfusion.
        self.assertEqual(len(entries), 77)
        bare = [flag for flag, lines in entries.items()
                if len(lines) == 1 and not re.search(r"\S {2,}\S", lines[0].strip())]
        self.assertEqual(bare, [])

    def test_no_flag_is_left_in_the_untitled_list_or_out_of_the_help(self):
        by_title = dict(self.sections(self.full()))
        self.assertEqual(by_title["options"], [])                # only -h lives there
        shown = [f for flags in by_title.values() for f in flags]
        self.assertEqual(sorted(shown), sorted(self.declared()))
        self.assertEqual(len(shown), len(set(shown)))

    def test_the_sections_come_in_the_order_a_user_needs_them(self):
        secs = [s for s in self.sections(self.full()) if s[0] not in ("options", "examples")]
        self.assertEqual([t for t, _ in secs][:4],
                         ["what to run", "where the frames are",
                          "what to do with the result", "the model"])
        by_title = dict(secs)
        self.assertEqual(by_title["what to run"], ["--task", "--tasks", "--guide"])
        self.assertEqual(by_title["where the frames are"][:2], ["--job", "--images"])
        self.assertEqual(by_title["what to do with the result"][:3],
                         ["--push", "--dry-run", "--stats"])
        self.assertIn("--head-crop", by_title["faceskel"])
        self.assertEqual(by_title["tracking"],
                         ["--tracker", "--track-gate", "--min-track-frames"])

    def test_the_usage_is_short_and_so_is_an_error(self):
        import contextlib
        import io
        usage = self.full().split("\n\n")[0]
        self.assertTrue(usage.startswith("usage: "))
        self.assertLessEqual(len(usage.splitlines()), 6)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
            an.main(["--task", "bbox"])
        self.assertEqual(e.exception.code, 2)
        said = err.getvalue().strip().splitlines()
        self.assertLessEqual(len(said), 8)
        self.assertIn("need --job or --images", said[-1])

    def test_which_task_the_help_is_limited_to(self):
        reg = an.load_registry()
        self.assertEqual(an.help_for_task(["--task", "face", "--help"], reg), "face")
        self.assertEqual(an.help_for_task(["-h", "--task=seg"], reg), "seg")
        for argv in (["--help"], ["--task", "face"], ["--task", "nosuch", "-h"],
                     ["-h", "--task"], ["--task=nosuch", "--help"], []):
            self.assertIsNone(an.help_for_task(argv, reg), argv)

    def _help(self, argv):
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = an.main(argv)
        return code, out.getvalue()

    def test_help_for_one_task_leaves_the_other_tasks_out(self):
        code, text = self._help(["--task", "face", "--help"])
        self.assertEqual(code, 0)
        self.assertIn("Flags that --task face reads", text)
        shown = set(self.entries(text))
        for flag in ("--job", "--push", "--model", "--point-label", "--max-subjects"):
            self.assertIn(flag, shown)
        for flag in ("--tracker", "--hfov", "--head-crop", "--epsilon", "--recover-model",
                     "--lane-step"):
            self.assertNotIn(flag, shown)
        self.assertNotIn("tracking", dict(self.sections(text)))      # no empty section left behind
        # the same request with = and the short form
        self.assertEqual(self._help(["-h", "--task=face"])[1], text)
        # and plain --help is still the whole list, through argparse's own exit
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as e:
            an.main(["--help"])
        self.assertEqual(e.exception.code, 0)
        self.assertEqual(len(self.entries(out.getvalue())), 77)

    @staticmethod
    def _reads():
        """task -> the flags its adapter reads, in its own body or in any
        module function it hands `a` to. Read from the source."""
        import ast
        import inspect
        tree = ast.parse(inspect.getsource(an))
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

        def reads(fn, seen):
            if fn.name in seen:
                return set()
            seen.add(fn.name)
            out = set()
            for node in ast.walk(fn):
                if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                        and node.value.id == "a"):
                    out.add(node.attr)
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id in funcs
                        and any(isinstance(x, ast.Name) and x.id == "a" for x in node.args)):
                    out |= reads(funcs[node.func.id], seen)
                # getattr(a, "name", fallback) is a read as well
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id == "getattr" and len(node.args) > 1
                        and isinstance(node.args[0], ast.Name) and node.args[0].id == "a"
                        and isinstance(node.args[1], ast.Constant)):
                    out.add(node.args[1].value)
            return out
        reg = an.load_registry()
        # dest -> flag, from the parser itself (argparse keeps this in _actions)
        flag_of = {act.dest: act.option_strings[0]
                   for act in an.build_parser(reg)._actions if act.option_strings}
        return {task: {flag_of[d] for d in reads(funcs[an.ADAPTERS[task].__name__], set())
                       if d in flag_of}
                for task in reg}

    def test_no_task_s_help_hides_a_flag_that_task_reads(self):
        reg = an.load_registry()
        used = self._reads()
        self.assertEqual(sorted(used), sorted(reg))
        self.assertIn("--riders", used["bbox"])             # read through getattr
        self.assertIn("--repair-classes", used["seg"])      # and so is this one
        self.assertIn("--repair-classes", used["segmask"])
        self.assertIn("--kp-conf", used["faceskel"])        # the three the first grouping hid
        self.assertIn("--min-area", used["drivable"])
        self.assertIn("--epsilon", used["lane"])
        for task in reg:
            shown = set(self.entries(an.build_parser(reg, for_task=task).format_help()))
            self.assertEqual(sorted(used[task] - shown), [], task)
            self.assertLess(len(shown), 50, task)            # and it is a real cut of the 69

    def test_a_parser_limited_to_a_task_still_takes_every_flag(self):
        reg = an.load_registry()
        argv = ["--task", "tracking", "--images", "x", "--tracker", "t.yaml", "--head-crop",
                "--hfov", "70", "--no-recover-misses"]
        self.assertEqual(vars(an.build_parser(reg, for_task="face").parse_args(argv)),
                         vars(an.build_parser(reg).parse_args(argv)))

    def test_the_closing_lines_name_every_flag_that_makes_a_run_do_something(self):
        import re
        import types
        idle = types.SimpleNamespace(job=1, images=None, push=False, clear=False, stats=False,
                                     dry_run=False)
        asked = [p for p in an.run_problems(idle) if p.startswith("nothing would happen")]
        self.assertEqual(len(asked), 1)
        needed = set(re.findall(r"--[a-z-]+", asked[0]))
        line = [l for l in self.full().splitlines() if l.startswith("A run needs one of")]
        self.assertEqual(len(line), 1)
        self.assertEqual(set(re.findall(r"--[a-z-]+", line[0])), needed)


class Riders(unittest.TestCase):
    """A person on a bicycle or motorcycle is a rider, not a pedestrian.

    A COCO detector says person for both, so on a job with a rider label every
    rider used to come out as pedestrian. The boxes below are real ones: the
    nearest rider in fixtures/testt/321.png and the motorcycle under him, as
    yolo11n drew them.
    """

    LABELS = {"pedestrian": 1, "rider": 2, "motorcycle": 3, "bicycle": 4, "car": 5}
    COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle"}
    PERSON = [595.0, 305.0, 779.0, 684.0]
    BIKE = [621.0, 493.0, 753.0, 762.0]

    def test_riding_is_a_matter_of_where_the_two_boxes_sit(self):
        self.assertTrue(an.riding(self.PERSON, self.BIKE))
        # two more pairs from the same photo: a scooter coming on, one going away
        self.assertTrue(an.riding([273, 295, 379, 499], [272, 369, 359, 524]))
        self.assertTrue(an.riding([838, 311, 967, 533], [851, 457, 965, 630]))
        # each of these breaks exactly one of the conditions
        self.assertFalse(an.riding([595, 305, 779, 800], self.BIKE))   # stands below its wheels
        self.assertFalse(an.riding([700, 305, 884, 684], self.BIKE))   # beside it, not on it
        self.assertFalse(an.riding([660, 420, 700, 560], self.BIKE))   # far behind: too small
        self.assertFalse(an.riding([640, 100, 740, 760], self.BIKE))   # near in front: too tall
        self.assertFalse(an.riding([595, 500, 779, 760], self.BIKE))   # head not above the bike
        self.assertFalse(an.riding([640, 300, 740, 520], self.BIKE))   # ends above the saddle
        self.assertFalse(an.riding([10, 10, 10, 50], self.BIKE))       # no box at all
        # a two-wheeler box of no height, right at the feet: nothing to divide by
        self.assertFalse(an.riding(self.PERSON, [621, 684, 753, 684]))

    def test_evidence_is_the_surest_two_wheeler_under_the_person(self):
        bikes = [(self.BIKE, 0.30), (self.BIKE, 0.62), ([0, 0, 50, 50], 0.99)]
        self.assertEqual(an.rider_evidence(self.PERSON, bikes), 0.62)
        self.assertEqual(an.rider_evidence(self.PERSON, [(self.BIKE, 0.14)]), 0.0)
        self.assertEqual(an.rider_evidence(self.PERSON, [(self.BIKE, 0.15)]), 0.15)
        self.assertEqual(an.rider_evidence(self.PERSON, []), 0.0)
        # measured values: change them only with a new measurement
        self.assertEqual((an.RIDER_FLOOR, an.RIDER_SURE), (0.15, 0.50))

    def test_the_rule_applies_only_where_it_can_be_right(self):
        self.assertTrue(an.can_ride(self.COCO, self.LABELS))
        # no rider label to write to
        self.assertFalse(an.can_ride(self.COCO, {"person": 1, "motorcycle": 2}))
        # a detector that knows riders itself
        self.assertFalse(an.can_ride({0: "person", 1: "rider", 3: "motorcycle"}, self.LABELS))
        # one that cannot see a two-wheeler, and one that cannot see a person
        self.assertFalse(an.can_ride({0: "person", 2: "car"}, self.LABELS))
        self.assertFalse(an.can_ride({1: "bicycle", 3: "motorcycle"}, self.LABELS))

    def run_bbox(self, found, judge=None, labels=None, **flags):
        """adapter_bbox on one blank frame. `found` and `judge` are what the
        proposer and one judge would detect with no threshold at all, as
        [(class id, box, confidence)]. Returns the shapes as (label, score),
        stderr, and the confidence each detector was asked to predict down to."""
        import contextlib
        import io
        import sys
        import types
        from unittest import mock
        labels = labels or self.LABELS
        asked, outer = {}, self

        class Box:
            def __init__(self, cls, xyxy, conf):
                self.cls, self.xyxy, self.conf = cls, [xyxy], conf

        class Yolo:
            def __init__(self, weights):
                self.weights = weights
                self.names = flags.get("names", {}).get(weights, outer.COCO)

            def predict(self, img, conf=0.25, verbose=False):
                asked.setdefault(self.weights, []).append(conf)
                rows = found if self.weights == "main.pt" else judge
                return [types.SimpleNamespace(boxes=[Box(c, b, p) for c, b, p in rows
                                                     if p >= conf])]

        ul = types.ModuleType("ultralytics")
        ul.YOLO = Yolo
        a = types.SimpleNamespace(model="main.pt", trust_weights=False,
                                  ensemble=["judge.pt"] if judge is not None else [],
                                  wanted=flags.get("wanted"), conf=0.25, iou_match=0.5,
                                  min_agreement=flags.get("min_agreement", 0.0))
        if "riders" in flags:
            a.riders = flags["riders"]
        frames = [{"index": 0, "name": "stub.png", "width": 1200, "height": 900,
                   "load": lambda: np.zeros((900, 1200, 3), np.uint8)}]
        err = io.StringIO()
        with mock.patch.dict(sys.modules, {"ultralytics": ul}), \
                mock.patch.object(an, "resolve_weights", lambda w, t: w), \
                contextlib.redirect_stderr(err):
            shapes, _ = an.adapter_bbox(frames, labels, a)
        name = {v: k for k, v in labels.items()}
        got = sorted(((name[s["label_id"]], s.get("score")) for s in shapes), key=str)
        return got, err.getvalue(), asked

    def test_a_person_on_a_strong_two_wheeler_becomes_a_rider(self):
        got, said, asked = self.run_bbox([(0, self.PERSON, 0.9), (3, self.BIKE, 0.8),
                                          (0, [10, 10, 60, 200], 0.9)])
        self.assertEqual(got, [("motorcycle", None), ("pedestrian", None), ("rider", None)])
        self.assertIn("1 person(s) on a two-wheeler labelled rider, 0 of them on thin evidence",
                      said)
        self.assertEqual(asked["main.pt"], [0.15])       # asked low enough to see a faint bike

    def test_thin_evidence_makes_a_rider_that_is_flagged_for_review(self):
        # the bike is under the detection threshold: it is evidence, and is not written
        got, said, _ = self.run_bbox([(0, self.PERSON, 0.9), (3, self.BIKE, 0.20)])
        self.assertEqual(got, [("rider", an.SCORE_REVIEW)])
        self.assertIn("1 of them on thin evidence", said)
        # just under the floor it is no evidence at all
        got, said, _ = self.run_bbox([(0, self.PERSON, 0.9), (3, self.BIKE, 0.14)])
        self.assertEqual(got, [("pedestrian", None)])
        self.assertNotIn("labelled rider", said)
        # a bike that is written can be thin evidence too, up to the sure mark
        got, _, _ = self.run_bbox([(0, self.PERSON, 0.9), (3, self.BIKE, 0.49)])
        self.assertEqual(got, [("motorcycle", None), ("rider", an.SCORE_REVIEW)])
        got, _, _ = self.run_bbox([(0, self.PERSON, 0.9), (3, self.BIKE, 0.50)])
        self.assertEqual(got, [("motorcycle", None), ("rider", None)])
        # and a person under the threshold is not written, rider or not
        got, _, _ = self.run_bbox([(0, self.PERSON, 0.20), (3, self.BIKE, 0.8)])
        self.assertEqual(got, [("motorcycle", None)])

    def test_the_rule_stays_off_where_it_does_not_apply(self):
        pair = [(0, self.PERSON, 0.9), (3, self.BIKE, 0.8)]
        # a job with no rider label: nothing changes, and the detector is asked as before
        got, said, asked = self.run_bbox(pair, labels={"pedestrian": 1, "motorcycle": 3})
        self.assertEqual(got, [("motorcycle", None), ("pedestrian", None)])
        self.assertEqual(asked["main.pt"], [0.25])
        self.assertNotIn("labelled rider", said)
        # switched off by hand
        got, _, asked = self.run_bbox(pair, riders=False)
        self.assertEqual(got, [("motorcycle", None), ("pedestrian", None)])
        self.assertEqual(asked["main.pt"], [0.25])
        # a detector with a rider class of its own is believed as it is
        own = {"main.pt": {0: "person", 1: "rider", 3: "motorcycle"}}
        got, _, _ = self.run_bbox(pair + [(1, [10, 10, 60, 200], 0.9)], names=own)
        self.assertEqual(got, [("motorcycle", None), ("pedestrian", None), ("rider", None)])

    def test_a_judge_confirms_a_rider_only_when_it_sees_one_too(self):
        pair = [(0, self.PERSON, 0.9), (3, self.BIKE, 0.8)]
        near = [596.0, 306.0, 778.0, 683.0]
        both = [(0, near, 0.9), (3, self.BIKE, 0.7)]
        # the judge sees the person on the bike as well
        got, _, asked = self.run_bbox(pair, judge=both)
        self.assertEqual(got, [("motorcycle", an.SCORE_CONFIRMED), ("rider", an.SCORE_CONFIRMED)])
        self.assertEqual(asked["judge.pt"], [0.15])
        # the judge sees the person and no bike: one person, two opinions
        got, _, _ = self.run_bbox(pair, judge=[(0, near, 0.9)])
        self.assertIn(("rider", an.SCORE_REVIEW), got)
        # that disagreement must not delete the person under --min-agreement
        got, _, _ = self.run_bbox(pair, judge=[(0, near, 0.9)], min_agreement=0.5)
        self.assertEqual(got, [("rider", an.SCORE_REVIEW)])
        # while a person no judge sees at all is still dropped by it
        got, _, _ = self.run_bbox(pair, judge=[], min_agreement=0.5)
        self.assertEqual(got, [])
        # the other way round: only the judge sees the bike, so the pedestrian is flagged
        got, _, _ = self.run_bbox([(0, self.PERSON, 0.9)], judge=both)
        self.assertEqual(got, [("pedestrian", an.SCORE_REVIEW)])
        # a judge that agrees does not rescue thin evidence
        got, _, _ = self.run_bbox([(0, self.PERSON, 0.9), (3, self.BIKE, 0.30)], judge=both)
        self.assertIn(("rider", an.SCORE_REVIEW), got)
        # a judge with no two-wheeler class cannot vote on riders, so a sure one is unscored
        blind = {"judge.pt": {0: "person", 2: "car"}}
        got, _, asked = self.run_bbox(pair, judge=[(0, near, 0.9)], names=blind)
        self.assertIn(("rider", None), got)
        self.assertEqual(asked["judge.pt"], [0.25])

    def test_one_object_whatever_it_is_called(self):
        judges = [[("pedestrian", self.PERSON)], [("car", self.PERSON)]]
        self.assertEqual(an.judge_seen("rider", self.PERSON, judges, 0.5), 0.5)
        self.assertEqual(an.judge_box("rider", self.PERSON, judges, 0.5), 0.0)
        # for anything that is not a person it is the same question as judge_box
        self.assertEqual(an.judge_seen("car", self.PERSON, judges, 0.5), 0.5)
        self.assertEqual(an.judge_seen("bus", self.PERSON, judges, 0.5), 0.0)
        self.assertEqual(an.judge_seen("rider", self.PERSON, [], 0.5), 1.0)
        self.assertEqual(an.judge_seen("rider", [0, 0, 5, 5], judges, 0.5), 0.0)

    def test_classes_filters_riders_by_their_new_name(self):
        pair = [(0, self.PERSON, 0.9), (3, self.BIKE, 0.8)]
        self.assertEqual(self.run_bbox(pair, wanted={"rider"})[0], [("rider", None)])
        self.assertEqual(self.run_bbox(pair, wanted={"pedestrian"})[0], [])

    def test_the_switch_is_on_the_command_line(self):
        import contextlib
        import io
        import os
        import shutil
        import tempfile
        from unittest import mock
        from PIL import Image
        reg = an.load_registry()
        self.assertIn("--riders", an.build_parser(reg, for_task="bbox").format_help())
        self.assertNotIn("--riders", an.build_parser(reg, for_task="seg").format_help())
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        Image.fromarray(np.zeros((20, 40, 3), np.uint8)).save(os.path.join(d, "a.png"))
        seen = []

        def fake(frames, label_map, a):
            seen.append(a.riders)
            return [], {}
        with mock.patch.dict(an.ADAPTERS, {"bbox": fake}), \
                contextlib.redirect_stderr(io.StringIO()):
            an.main(["--task", "bbox", "--images", d, "--dry-run"])
            an.main(["--task", "bbox", "--images", d, "--dry-run", "--no-riders"])
        self.assertEqual(seen, [True, False])


class ClassRepair(unittest.TestCase):
    """seg takes two classes from the detector: who rides, and which two-wheeler.

    The segmenter learned on German streets. On 36 street photos full of
    scooters it wrote 44 scooters as bicycle and 99 of 160 riders as person.
    The boxes here are small made-up ones; the numbers the rules rest on are
    in the comment above annotate.REPAIR_MATCH, each judged by eye.
    """

    REGION = (40, 10, 59, 49)                 # a person region, inclusive pixel box
    PERSON = [40.0, 10.0, 60.0, 50.0]         # the detector's box round that person
    BIKE = [38.0, 28.0, 62.0, 52.0]           # and the two-wheeler under them
    SCOOTER = (20, 30, 43, 51)                # a two-wheeler region
    OVER_IT = [20.0, 30.0, 44.0, 52.0]        # a detector box that covers it

    def test_only_the_other_kind_of_box_renames_a_two_wheeler(self):
        f = an.two_wheeler_class
        self.assertEqual(f("bicycle", self.SCOOTER, [(self.OVER_IT, 0.6, "motorcycle")], 0.05),
                         "motorcycle")
        self.assertEqual(f("motorcycle", self.SCOOTER, [(self.OVER_IT, 0.6, "bicycle")], 0.05),
                         "bicycle")
        # its own kind covers it too: the segmenter's word stands, however faint that box
        both = [(self.OVER_IT, 0.9, "motorcycle"), (self.OVER_IT, 0.06, "bicycle")]
        self.assertEqual(f("bicycle", self.SCOOTER, both, 0.05), "bicycle")
        # unless that box is under the vouching floor, where it vouches for nothing
        faint = [(self.OVER_IT, 0.9, "motorcycle"), (self.OVER_IT, 0.04, "bicycle")]
        self.assertEqual(f("bicycle", self.SCOOTER, faint, 0.05), "motorcycle")
        # nothing boxed, or the box is somewhere else
        self.assertEqual(f("bicycle", self.SCOOTER, [], 0.05), "bicycle")
        away = [([60.0, 0.0, 80.0, 20.0], 0.9, "motorcycle")]
        self.assertEqual(f("bicycle", self.SCOOTER, away, 0.05), "bicycle")

    def test_covering_means_half_of_the_smaller_box(self):
        f = an.two_wheeler_class
        half = [32.0, 30.0, 56.0, 52.0]           # same size, shares exactly half
        under = [33.0, 30.0, 57.0, 52.0]          # one column less
        self.assertEqual(f("bicycle", self.SCOOTER, [(half, 0.9, "motorcycle")], 0.05),
                         "motorcycle")
        self.assertEqual(f("bicycle", self.SCOOTER, [(under, 0.9, "motorcycle")], 0.05),
                         "bicycle")
        # and the same measure decides whether its own kind covers it
        own = [(self.OVER_IT, 0.9, "motorcycle"), (half, 0.5, "bicycle")]
        self.assertEqual(f("bicycle", self.SCOOTER, own, 0.05), "bicycle")
        own = [(self.OVER_IT, 0.9, "motorcycle"), (under, 0.5, "bicycle")]
        self.assertEqual(f("bicycle", self.SCOOTER, own, 0.05), "motorcycle")

    def test_a_motorbike_parked_behind_a_bicycle_keeps_its_class(self):
        # Measured, img_025: the motorbike's region lies inside the bicycle's
        # box (0.82) and its own motorcycle box is a faint 0.19. Letting the
        # surest covering box speak called it a bicycle.
        bikes = [([10.0, 20.0, 60.0, 58.0], 0.82, "bicycle"), (self.OVER_IT, 0.19, "motorcycle")]
        self.assertEqual(an.two_wheeler_class("motorcycle", self.SCOOTER, bikes, 0.05),
                         "motorcycle")

    def test_a_faint_box_of_the_other_kind_is_no_evidence(self):
        f = an.two_wheeler_class
        self.assertEqual(f("bicycle", self.SCOOTER, [(self.OVER_IT, 0.14, "motorcycle")], 0.05),
                         "bicycle")
        self.assertEqual(f("bicycle", self.SCOOTER, [(self.OVER_IT, 0.15, "motorcycle")], 0.05),
                         "motorcycle")
        # a run with a higher vouching floor asks that much of the other kind too
        self.assertEqual(f("bicycle", self.SCOOTER, [(self.OVER_IT, 0.25, "motorcycle")], 0.30),
                         "bicycle")
        self.assertEqual(f("bicycle", self.SCOOTER, [(self.OVER_IT, 0.30, "motorcycle")], 0.30),
                         "motorcycle")
        self.assertEqual(an.RIDER_FLOOR, 0.15)

    def test_what_is_not_a_two_wheeler_region_passes_through(self):
        bikes = [(self.OVER_IT, 0.9, "motorcycle")]
        self.assertEqual(an.two_wheeler_class("car", self.SCOOTER, bikes, 0.05), "car")
        self.assertEqual(an.two_wheeler_class("bicycle", None, bikes, 0.05), "bicycle")

    def test_a_region_asks_the_detector_person_that_fits_it(self):
        f = an.region_rider_evidence
        people, bikes = [(self.PERSON, 0.9)], [(self.BIKE, 0.7, "motorcycle")]
        self.assertEqual(f(self.REGION, people, bikes, 0.05), 0.7)
        # a bicycle counts the same, and the surest two-wheeler under them answers
        two = [(self.BIKE, 0.3, "bicycle"), (self.BIKE, 0.6, "motorcycle")]
        self.assertEqual(f(self.REGION, people, two, 0.05), 0.6)
        # nobody boxed, no two-wheeler, no region
        self.assertEqual(f(self.REGION, [], bikes, 0.05), 0.0)
        self.assertEqual(f(self.REGION, people, [], 0.05), 0.0)
        self.assertEqual(f(None, people, bikes, 0.05), 0.0)
        # a detector person under the vouching floor is not asked
        self.assertEqual(f(self.REGION, [(self.PERSON, 0.04)], bikes, 0.05), 0.0)
        self.assertEqual(f(self.REGION, [(self.PERSON, 0.05)], bikes, 0.05), 0.7)

    def test_the_fit_has_to_reach_the_measured_overlap(self):
        f = an.region_rider_evidence
        people, bikes = [(self.PERSON, 0.9)], [(self.BIKE, 0.7, "motorcycle")]
        # Measured: under 0.3 a woman standing behind a rider took his box.
        self.assertEqual(f((42, 12, 47, 19), people, bikes, 0.05), 0.0)
        # the top 12 rows of the detector's box are 0.30 of it, the top 11 are 0.275
        self.assertEqual(f((40, 10, 59, 21), people, bikes, 0.05), 0.7)
        self.assertEqual(f((40, 10, 59, 20), people, bikes, 0.05), 0.0)
        self.assertEqual(an.REPAIR_MATCH, 0.3)       # measured: change it with a new measurement

    def test_the_best_fitting_person_answers_not_the_surest(self):
        f = an.region_rider_evidence
        bike = [([38.0, 8.0, 62.0, 56.0], 0.8, "motorcycle")]
        walker = ([40.0, 10.0, 60.0, 50.0], 0.30)    # the region exactly; head under the bike's top
        rider = ([40.0, 2.0, 60.0, 50.0], 0.99)      # a looser fit, and on the bike
        self.assertEqual(f(self.REGION, [rider], bike, 0.05), 0.8)
        self.assertEqual(f(self.REGION, [rider, walker], bike, 0.05), 0.0)
        self.assertEqual(f(self.REGION, [walker, rider], bike, 0.05), 0.0)

    def test_what_a_region_is_written_as(self):
        f = an.repaired_class
        people = [(self.PERSON, 0.9)]
        sure, thin = [(self.BIKE, 0.5, "motorcycle")], [(self.BIKE, 0.49, "motorcycle")]
        self.assertEqual(f("person", self.REGION, people, sure, 0.05), ("rider", False))
        self.assertEqual(f("person", self.REGION, people, thin, 0.05), ("rider", True))
        self.assertEqual(f("person", self.REGION, people, [], 0.05), ("person", False))
        self.assertEqual(an.RIDER_SURE, 0.50)
        # a two-wheeler change is always one to look at again, however sure the box
        over = [(self.OVER_IT, 0.95, "motorcycle")]
        self.assertEqual(f("bicycle", self.SCOOTER, [], over, 0.05), ("motorcycle", True))
        self.assertEqual(f("motorcycle", self.SCOOTER, [], over, 0.05), ("motorcycle", False))
        self.assertEqual(f("car", self.SCOOTER, people, over, 0.05), ("car", False))
        # a rider is never turned back into a person: the segmenter's rider was right 61 in 62
        self.assertEqual(f("rider", self.REGION, people, [], 0.05), ("rider", False))

    def test_the_summary_says_what_was_changed(self):
        self.assertEqual(an.repair_notes({}), [])
        self.assertEqual(an.repair_notes({("person", "rider"): [5, 2]}),
                         ["5 person region(s) on a two-wheeler written as rider, 2 of them "
                          "on thin evidence and scored 0.4 for review"])
        swaps = {("motorcycle", "bicycle"): [1, 1], ("bicycle", "motorcycle"): [3, 3]}
        self.assertEqual(an.repair_notes(swaps),
                         ["4 two-wheeler region(s) written as the class the detector saw "
                          "(3 bicycle to motorcycle, 1 motorcycle to bicycle), scored 0.4 "
                          "for review"])
        swaps[("person", "rider")] = [1, 0]
        self.assertEqual(len(an.repair_notes(swaps)), 2)

    def test_the_switch_is_on_the_command_line(self):
        import contextlib
        import io
        import os
        import shutil
        import tempfile
        from unittest import mock
        from PIL import Image
        reg = an.load_registry()
        for task in ("seg", "segmask"):
            self.assertIn("--repair-classes", an.build_parser(reg, for_task=task).format_help())
        self.assertNotIn("--repair-classes", an.build_parser(reg, for_task="bbox").format_help())
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        Image.fromarray(np.zeros((20, 40, 3), np.uint8)).save(os.path.join(d, "a.png"))
        seen = []

        def fake(frames, label_map, a):
            seen.append(a.repair_classes)
            return [], {}
        with mock.patch.dict(an.ADAPTERS, {"seg": fake}), \
                contextlib.redirect_stderr(io.StringIO()):
            an.main(["--task", "seg", "--images", d, "--dry-run"])
            an.main(["--task", "seg", "--images", d, "--dry-run", "--no-repair-classes"])
        self.assertEqual(seen, [True, False])


class PoseLooksOnceAtItsOwnSize(unittest.TestCase):
    """pose and skeleton hand the picture to the model at the model's own size.

    Measured 2026-11-21 (backlog P6, 66 photos): a larger input finds more
    small people, 348 figures at 1280 against 217 at 640, and takes close-up
    people apart. On fixtures/mptest the two whole figures of 13 and 11 joints
    become scraps of 3 and 4, and there are still 2 of them, so a count of
    shapes does not notice. regress.py counts the joints seen as well.
    """

    def test_neither_task_chooses_an_input_size(self):
        stub = PoseHiddenJoints()
        mod = stub._yolo([stub._person()])
        asked, plain = [], mod.YOLO.predict

        def predict(self, img, **kw):
            asked.append(sorted(kw))
            return plain(self, img)
        mod.YOLO.predict = predict
        stub._yolo = lambda people: mod
        for task in ("pose", "skeleton"):
            stub._run(task, [stub._person()])
        self.assertEqual(asked, [["conf", "verbose"], ["conf", "verbose"]])

    def test_regress_reads_the_joints_from_what_the_tasks_print(self):
        import regress
        stub = PoseHiddenJoints()
        people = [stub._person(), stub._person(hidden=(3, 4))]     # 12 and 15 joints seen
        for task in ("pose", "skeleton"):
            said = stub._run(task, people, min_joints=3)[1]
            self.assertEqual(regress.joints_seen(task, said), 27, task)

    def test_the_record_is_the_two_whole_figures(self):
        import regress
        self.assertEqual(regress.JOINTS, {"pose": 24, "skeleton": 24})
        # what the two tasks print on fixtures/mptest
        pose = "  10 hidden joint(s) left out of 2 figure(s), scored below --kp-conf 0.50"
        skel = "  10 joint(s) of 34 marked outside, so 71% were visible"
        self.assertEqual(regress.joint_check("pose", pose), (24, True))
        self.assertEqual(regress.joint_check("skeleton", skel), (24, True))
        self.assertEqual(regress.joint_check("skeleton", skel.replace("outside", "occluded")),
                         (24, True))

    def test_two_scraps_do_not_pass_for_two_people(self):
        import regress
        # the same fixtures with the model forced to 1280: still 2 figures
        pose = "  27 hidden joint(s) left out of 2 figure(s), scored below --kp-conf 0.50"
        skel = "  27 joint(s) of 34 marked outside, so 21% were visible"
        self.assertEqual(regress.joint_check("pose", pose), (7, False))
        self.assertEqual(regress.joint_check("skeleton", skel), (7, False))

    def test_a_run_that_says_nothing_about_joints_fails_the_check(self):
        import regress
        self.assertIsNone(regress.joints_seen("pose", "2 shapes over 4 frames in 3.1s"))
        self.assertEqual(regress.joint_check("pose", "2 shapes over 4 frames"), (None, False))
        self.assertEqual(regress.joint_check("skeleton", ""), (None, False))

    def test_only_the_two_joint_tasks_are_asked(self):
        import regress
        for task in regress.CASES:
            if task not in ("pose", "skeleton"):
                self.assertIsNone(
                    regress.joint_check(task, "10 joint(s) of 34 marked outside"), task)

    def _regress_pose(self, said):
        """regress.py's own main for the pose case, told what the run printed."""
        import contextlib
        import io
        import sys
        from unittest import mock
        import regress
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["regress.py", "--only", "pose"]), \
                mock.patch.object(regress, "FIX", regress.HERE), \
                mock.patch.object(regress, "run_task", lambda task: (2, 4, None, said)), \
                contextlib.redirect_stdout(out):
            code = regress.main()
        return code, out.getvalue()

    def test_the_regression_fails_on_scraps_while_the_count_holds(self):
        code, said = self._regress_pose("  27 hidden joint(s) left out of 2 figure(s)")
        self.assertEqual(code, 1)
        self.assertRegex(said, r"pose\s+2 shapes over 4 frames\s+ok")
        self.assertIn("7 of 34 joints seen   EXPECTED 24", said)
        self.assertIn("off the recorded baseline: pose joints", said)

    def test_the_regression_passes_on_the_whole_figures_and_counts_the_check(self):
        code, said = self._regress_pose("  10 hidden joint(s) left out of 2 figure(s)")
        self.assertEqual(code, 0)
        self.assertIn("24 of 34 joints seen   ok", said)
        self.assertIn("all 2 case(s) match the recorded baseline", said)


class WhoProposes(unittest.TestCase):
    """bbox: yolo11s proposes the boxes and yolo11n judges them.

    Measured 2026-11-22 on 50 photos, every box that only one of the two
    detectors held judged by eye: of the 199 only yolo11s held, 159 were
    right; of the 68 only yolo11n held, 38 were. With yolo11n proposing, as it
    did until then, 172 real objects that yolo11s had found were never
    written. Agreement is symmetric, so the confirmed boxes are the same
    whichever way round the two are used.
    """

    def test_the_first_listed_judge_that_is_not_the_model(self):
        spec = {"judges": ["a.pt", "b.pt", "c.pt"]}
        self.assertEqual(an.default_judges(spec, "a.pt"), ["b.pt"])
        self.assertEqual(an.default_judges(spec, "b.pt"), ["a.pt"])
        self.assertEqual(an.default_judges(spec, "someone/else"), ["a.pt"])
        # the same file under another folder is still the model itself
        self.assertEqual(an.default_judges(spec, "weights/a.pt"), ["b.pt"])
        self.assertEqual(an.default_judges({"judges": ["hub/a.pt", "b.pt"]}, "a.pt"), ["b.pt"])
        # one judge at most, and none where there is nobody else to ask
        self.assertEqual(an.default_judges({"judges": ["a.pt"]}, "a.pt"), [])
        self.assertEqual(an.default_judges({"judges": []}, "a.pt"), [])
        self.assertEqual(an.default_judges({"judges": None}, "a.pt"), [])
        self.assertEqual(an.default_judges({}, "a.pt"), [])

    def test_the_registry_pairs_the_two_detectors(self):
        bbox = an.load_registry()["bbox"]
        # measured (see the class note): change it with a new measurement
        self.assertEqual(bbox["default_model"], "yolo11s.pt")
        self.assertEqual(an.default_judges(bbox, bbox["default_model"]), ["yolo11n.pt"])
        self.assertEqual(an.default_judges(bbox, "yolo11n.pt"), ["yolo11s.pt"])
        self.assertEqual(an.default_judges(bbox, bbox["opt_in_model"]), ["yolo11s.pt"])
        # whatever is named, exactly one other model checks it
        for model in [bbox["default_model"]] + bbox["alternatives"]:
            judges = an.default_judges(bbox, model)
            self.assertEqual(len(judges), 1, model)
            self.assertNotEqual(judges[0], model)
        self.assertIn("yolo11n.pt", bbox["alternatives"])
        self.assertNotIn(bbox["default_model"], bbox["alternatives"])
        # the registry no longer calls the opt-in weights the default
        self.assertNotIn("DEFAULT model dronefreak", bbox["caveat"])

    def test_tracking_keeps_its_own_detector(self):
        # Measured separately (B8): on the night sequence tracking is built
        # around, yolo11s found nothing yolo11n missed. And tracking has no
        # judge, so it is not on the list of tasks judged by default.
        self.assertEqual(an.load_registry()["tracking"]["default_model"], "yolo11n.pt")
        self.assertEqual(an.DEFAULT_JUDGED, ("bbox",))

    def test_the_demos_follow_the_registry(self):
        import inspect
        import demo
        import demo_push
        bbox = an.load_registry()["bbox"]
        a = demo.args_for("bbox")
        self.assertEqual(a.model, bbox["default_model"])
        self.assertEqual(a.ensemble, an.default_judges(bbox, bbox["default_model"]))
        # a named model or ensemble wins, as on the command line
        self.assertEqual(demo.args_for("bbox", model="yolo11n.pt").ensemble, ["yolo11s.pt"])
        self.assertEqual(demo.args_for("bbox", ensemble=[]).ensemble, [])
        self.assertEqual(demo.args_for("bbox", ensemble=["x.pt"]).ensemble, ["x.pt"])
        # seg judges stay opt-in, and other settings still pass through
        self.assertEqual(demo.args_for("seg").ensemble, [])
        self.assertEqual(demo.args_for("lane", lane_label="lane/single white").lane_label,
                         "lane/single white")
        # neither harness names a detector of its own for the bbox demo
        self.assertEqual([p[4] for p in demo_push.PLAN if p[1] == "bbox"], [{}])
        listed = inspect.getsource(demo).split("DEMOS = [", 1)[1].split("\ndef main", 1)[0]
        self.assertNotIn("yolo11", listed)
        self.assertIn('demo_simple("bbox", "segtest", "rectangle", pick=0)', listed)

    def test_both_demo_harnesses_hand_the_adapter_that_pairing(self):
        # Harness drift has bitten before: for a while the two demo scripts
        # pushed boxes without the judge the command line ran.
        from unittest import mock
        import demo
        import demo_push
        seen = []

        def fake(frames, label_map, a):
            seen.append((a.model, list(a.ensemble)))
            return [], {}
        frame = {"index": 0, "name": "x.png", "width": 4, "height": 4}
        plan = [p for p in demo_push.PLAN if p[1] == "bbox"][0]
        with mock.patch.dict(an.ADAPTERS, {"bbox": fake}), \
                mock.patch.object(demo, "frames_from", lambda folder, limit=None: [frame]), \
                mock.patch.object(demo, "render_shapes", lambda f, shapes, kind: (None, 0)):
            demo.demo_simple("bbox", "segtest", "rectangle")
            got = demo_push.push_image_demo("http://nowhere.invalid", "no-token", *plan)
        self.assertEqual(seen, [("yolo11s.pt", ["yolo11n.pt"])] * 2)
        self.assertIsNone(got[0])                # the adapter drew nothing, so nothing was sent
        self.assertEqual(plan[4], {})            # and the plan itself was left as it was

    SAID = ("  boxes: 36 confirmed by a judge, 16 left for review (score 0.4), "
            "0 of a class no judge can name")

    def test_the_regression_runs_the_default_and_expects_its_judge(self):
        import regress
        self.assertEqual(regress.CASES["bbox"], ("segtest", [], 52, 3))
        self.assertEqual(regress.REVIEWED, {"bbox": (36, 16)})
        self.assertEqual(regress.review_check("bbox", self.SAID), ((36, 16), True))
        # the pairing as it was: the same boxes confirmed, other one-sided ones
        self.assertEqual(regress.review_check("bbox", self.SAID.replace("16 left", "4 left")),
                         ((36, 4), False))
        self.assertEqual(regress.review_check("bbox", self.SAID.replace("36 conf", "35 conf")),
                         ((35, 16), False))
        # no judge ran, which is what the guided mode's own choice did for weeks
        self.assertEqual(regress.review_check("bbox", "52 shapes over 3 frames in 6.5s"),
                         (None, False))
        for task in regress.CASES:
            if task != "bbox":
                self.assertIsNone(regress.review_check(task, self.SAID), task)

    def test_regress_reads_the_line_the_adapter_prints(self):
        import regress
        car, far = [100.0, 100.0, 200.0, 180.0], [300.0, 100.0, 340.0, 130.0]
        _, said, _ = Riders().run_bbox([(2, car, 0.9), (2, far, 0.6)], judge=[(2, car, 0.8)])
        self.assertEqual(regress.review_check("bbox", said), ((1, 1), False))
        # and with the judge switched off there is no such line to read
        _, said, _ = Riders().run_bbox([(2, car, 0.9), (2, far, 0.6)])
        self.assertEqual(regress.review_check("bbox", said), (None, False))
        self.assertIn("no judge detector", said)
        self.assertIn("leave --ensemble out", said)

    def _regress_bbox(self, said):
        """regress.py's own main for the bbox case, told what the run printed."""
        import contextlib
        import io
        import sys
        from unittest import mock
        import regress
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["regress.py", "--only", "bbox"]), \
                mock.patch.object(regress, "FIX", regress.HERE), \
                mock.patch.object(regress, "run_task", lambda task: (52, 3, None, said)), \
                contextlib.redirect_stdout(out):
            code = regress.main()
        return code, out.getvalue()

    def test_the_regression_fails_when_no_judge_reported_though_the_count_holds(self):
        code, said = self._regress_bbox("52 shapes over 3 frames in 6.5s")
        self.assertEqual(code, 1)
        self.assertRegex(said, r"bbox\s+52 shapes over 3 frames\s+ok")
        self.assertIn("no judge reported   EXPECTED 36 confirmed, 16 for review", said)
        self.assertIn("off the recorded baseline: bbox judge", said)

    def test_the_regression_passes_with_the_judge_and_counts_the_check(self):
        code, said = self._regress_bbox(self.SAID)
        self.assertEqual(code, 0)
        self.assertIn("36 confirmed, 16 for review   ok", said)
        self.assertIn("all 2 case(s) match the recorded baseline", said)


class OneSkeletonAPicture(unittest.TestCase):
    """The pose guideline wants one skeleton a picture, the driver's.

    Measured 2026-11-22 on the 230 photos of the Day 4 keypoint lab: 88 got
    more than one skeleton, and the coverage report, which had always marked
    a second face, said nothing about a second body on any of them. It marks
    the frame now and the run names it. Nothing is removed: which figure is
    the driver could not be measured, and on the one single-subject picture
    that got two skeletons the largest was a bystander.
    """

    TEXT = "2 body skeletons labelled; the guideline wants only the driver's"

    def test_a_second_body_skeleton_is_flagged_as_a_second_face_always_was(self):
        cov = CoverageReport()
        self.assertEqual(cov.one([cov.body(0), cov.body(0)]), ("suspect", self.TEXT))
        self.assertIn("3 body skeletons labelled", cov.one([cov.body(0)] * 3)[1])
        # one body is nothing to report, with a face beside it or without
        self.assertEqual(cov.one([cov.body(0)]), ("ok", ""))
        self.assertEqual(cov.one(cov.face(0) + [cov.body(0)]), ("ok", ""))
        # and the face rule is its own: two faces and one body is a face problem only
        status, text = cov.one(cov.face(0) + cov.face(0) + [cov.body(0)])
        self.assertEqual(status, "suspect")
        self.assertNotIn("body skeletons", text)

    def test_one_body_on_each_of_two_frames_is_one_each(self):
        cov = CoverageReport()
        rows = cov.rows([cov.body(0), cov.body(1)], frames=(0, 1))
        self.assertEqual([(r["status"], r["objects"]) for r in rows], [("ok", 1), ("ok", 1)])

    def test_what_the_job_holds_and_what_a_run_would_add_count_together(self):
        # A reference skeleton already on the frame plus the run's own one is
        # the duplicate that --skip-annotated exists to avoid.
        cov = CoverageReport()
        r = cov.rows([cov.body(0)], proposed=[cov.body(0)])[0]
        self.assertEqual((r["status"], r["objects"], r["proposed"]), ("suspect", 2, 1))
        self.assertEqual(r["problems"], [self.TEXT])

    def test_only_17_joint_bodies_are_counted(self):
        cov = CoverageReport()
        whole = cov.body(0)
        partial = dict(whole, elements=whole["elements"][:5])     # some other skeleton label
        self.assertEqual(cov.one([whole, partial]), ("ok", ""))
        box = {"frame": 0, "label_id": 800, "type": "rectangle", "points": [0, 0, 5, 5]}
        self.assertEqual(cov.one([whole, box]), ("ok", ""))

    def test_it_is_said_once_before_each_body_s_own_problems(self):
        cov = CoverageReport()
        r = cov.rows([cov.body(0, swap=(6,)), cov.body(0, outside=(9,))],
                     notes={0: [("info", "from the run")]})[0]
        self.assertEqual(r["status"], "suspect")
        self.assertEqual(r["problems"], ["from the run", self.TEXT,
                                         "R joint left of its L twin: 6/7",
                                         "1 of 17 joints not placed (9)"])

    def test_the_line_for_a_run(self):
        self.assertEqual(
            an.crowded_note([3, 7]),
            "  2 frame(s) got more than one skeleton: 3, 7. The course's pose guideline "
            "wants one a picture, the driver's. Nothing was removed, so delete the others "
            "in CVAT; --report lists these frames as suspect")
        long = an.crowded_note(list(range(40, 54)))
        self.assertIn("14 frame(s) got more than one skeleton: "
                      "40, 41, 42, 43, 44, 45, 46, 47, 48, 49 and 4 more. ", long)
        self.assertNotIn("50", long)
        self.assertNotIn("more.", an.crowded_note(list(range(10))))     # exactly ten: all listed
        self.assertIn("1 frame(s)", an.crowded_note([0]))

    def test_a_skeleton_run_names_the_frames_and_removes_nothing(self):
        stub = PoseHiddenJoints()
        two = [stub._person(), stub._person(hidden=(3, 4))]
        shapes, said = stub._run("skeleton", two, min_joints=3)
        self.assertEqual(len(shapes), 2)
        self.assertIn("1 frame(s) got more than one skeleton: 0. ", said)
        self.assertIn("Nothing was removed", said)
        # one figure, or one figure and a scrap that was dropped, is not a crowd
        shapes, said = stub._run("skeleton", [stub._person()], min_joints=3)
        self.assertEqual(len(shapes), 1)
        self.assertNotIn("more than one skeleton", said)
        fist = stub._person(hidden=tuple(range(16)))
        shapes, said = stub._run("skeleton", [stub._person(), fist], min_joints=3)
        self.assertEqual(len(shapes), 1)
        self.assertNotIn("more than one skeleton", said)

    def test_frames_are_named_by_their_cvat_numbers(self):
        # On a job that is not the first part of its task, a frame's number in
        # CVAT is not its place in the run (job 1819 holds frames 30 to 59).
        import contextlib
        import io
        import sys
        import types
        from unittest import mock
        stub = PoseHiddenJoints()
        people = [stub._person(), stub._person(hidden=(3, 4))]
        a = types.SimpleNamespace(model="pose.pt", trust_weights=False,
                                  skeleton_label="person", conf=0.25, kp_conf=0.5,
                                  min_joints=3, hidden="outside")
        frames = [{"index": i, "number": 30 + i, "name": "f%d.png" % i, "width": 400,
                   "height": 300, "load": lambda: np.zeros((300, 400, 3), np.uint8)}
                  for i in (1, 2)]
        err = io.StringIO()
        with mock.patch.dict(sys.modules, {"ultralytics": stub._yolo(people)}), \
                mock.patch.object(an, "resolve_weights", lambda w, t: w), \
                contextlib.redirect_stderr(err):
            shapes, _ = an.adapter_skeleton(frames, {"person": 7}, a)
        self.assertEqual(len(shapes), 4)
        self.assertIn("2 frame(s) got more than one skeleton: 31, 32. ", err.getvalue())

    def test_the_points_task_has_no_such_rule(self):
        # pose writes loose points for any job; the one-skeleton rule belongs
        # to the course's skeleton job.
        stub = PoseHiddenJoints()
        shapes, said = stub._run("pose", [stub._person(), stub._person()], min_joints=3)
        self.assertEqual(len(shapes), 2)
        self.assertNotIn("more than one skeleton", said)

    def test_the_regression_still_reads_the_joints_past_the_new_line(self):
        import regress
        stub = PoseHiddenJoints()
        two = [stub._person(), stub._person(hidden=(3, 4))]         # 12 and 15 joints seen
        said = stub._run("skeleton", two, min_joints=3)[1]
        self.assertIn("more than one skeleton", said)
        self.assertEqual(regress.joints_seen("skeleton", said), 27)

    def test_a_report_on_a_dry_run_carries_the_flag(self):
        # End to end through the command line: two figures on one picture,
        # --report on a folder, and the file says what to do about it.
        import contextlib
        import io
        import os
        import shutil
        import sys
        import tempfile
        from unittest import mock
        from PIL import Image
        stub = PoseHiddenJoints()
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        Image.fromarray(np.zeros((300, 400, 3), np.uint8)).save(os.path.join(d, "a.png"))
        report = os.path.join(d, "out", "report.md")
        people = [stub._person(hidden=()), stub._person(hidden=())]
        with mock.patch.dict(sys.modules, {"ultralytics": stub._yolo(people)}), \
                mock.patch.object(an, "resolve_weights", lambda w, t: w), \
                contextlib.redirect_stderr(io.StringIO()), \
                contextlib.redirect_stdout(io.StringIO()):
            an.main(["--task", "skeleton", "--images", d, "--dry-run", "--report", report])
        with open(report, encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("1 frames: 0 empty, 1 suspect, 0 incomplete, 0 ok.", text)
        self.assertIn(self.TEXT, text)


class TheRecordingCar(unittest.TestCase):
    """A box along the bottom of a dashcam frame is the recording car's own
    bonnet, and bbox scores it for review whatever a judge said.

    Measured 2026-11-22 on 22 BDD100K frames, each looked at: the recording
    car shows on 16, yolo11s boxed it as car on 4 and yolo11n held the same
    box on 2, so two were written as confirmed. The course's box guideline
    has no rule for the recording car and sends a case with no rule to
    review, so the box is kept and flagged and the run names the frames. The
    boxes below are real ones, as the two detectors drew them.
    """

    COCO = {0: "person", 2: "car", 5: "bus", 7: "truck"}
    LABELS = {"pedestrian": 1, "car": 2, "bus": 3, "truck": 4}
    FRAME = (1280, 720)
    BONNETS = ([3.8, 581.3, 1279.3, 711.1],        # Day 3 frame 7d83710e, yolo11s car 0.62
               [5.3, 580.5, 1264.8, 709.2],        # the same bonnet, yolo11n car 0.37
               [5.7, 525.3, 1276.2, 708.0],        # Day 11 A04, yolo11s car 0.63
               [3.4, 527.4, 1280.0, 714.0],        # the same bonnet, yolo11n car 0.37
               [4.4, 525.2, 1277.3, 707.7],        # Day 11 A05, yolo11s car 0.30
               [7.2, 597.8, 1275.1, 714.8])        # Day 11 A10, yolo11s car 0.51
    CAR_AHEAD = [266.3, 432.2, 749.3, 715.9]       # a car close ahead, cut by the bottom edge

    def yolo(self, found, judge):
        """A stand-in ultralytics. `found` is what any proposer detects and
        `judge` what a judge does, each [(class id, box, confidence)]."""
        import os
        import types
        outer = self

        class Box:
            def __init__(self, cls, xyxy, conf):
                self.cls, self.xyxy, self.conf = cls, [xyxy], conf

        class Yolo:
            def __init__(self, weights):
                self.judging = os.path.basename(str(weights)) in ("judge.pt", "yolo11n.pt")
                self.names = outer.COCO

            def predict(self, img, conf=0.25, verbose=False):
                rows = judge if self.judging else found
                return [types.SimpleNamespace(boxes=[Box(c, b, p) for c, b, p in rows
                                                     if p >= conf])]

        ul = types.ModuleType("ultralytics")
        ul.YOLO = Yolo
        return ul

    def run_bbox(self, found, judge=None, size=None, number=None, min_agreement=0.0,
                 record=None):
        """adapter_bbox on one blank frame of `size`, which the frame's record
        gives as `record` when that differs. Returns the shapes as (label,
        score), what the run said, and the notes it left for the report."""
        import contextlib
        import io
        import sys
        import types
        from unittest import mock
        W, H = size or self.FRAME
        a = types.SimpleNamespace(model="main.pt", trust_weights=False,
                                  ensemble=["judge.pt"] if judge is not None else [],
                                  wanted=None, conf=0.25, iou_match=0.5,
                                  min_agreement=min_agreement, frame_notes={})
        on_record = record or (W, H)
        frame = {"index": 0, "name": "stub.png", "width": on_record[0], "height": on_record[1],
                 "load": lambda: np.zeros((H, W, 3), np.uint8)}
        if number is not None:
            frame["number"] = number
        err = io.StringIO()
        with mock.patch.dict(sys.modules, {"ultralytics": self.yolo(found, judge or [])}), \
                mock.patch.object(an, "resolve_weights", lambda w, t: w), \
                contextlib.redirect_stderr(err):
            shapes, _ = an.adapter_bbox([frame], self.LABELS, a)
        name = {v: k for k, v in self.LABELS.items()}
        got = sorted(((name[s["label_id"]], s.get("score")) for s in shapes), key=str)
        return got, err.getvalue(), a.frame_notes

    def test_a_bonnet_is_told_by_where_its_box_sits(self):
        for box in self.BONNETS:
            self.assertTrue(an.own_car_box(box, *self.FRAME), box)
        # real traffic that reaches the bottom edge of its picture
        self.assertFalse(an.own_car_box(self.CAR_AHEAD, *self.FRAME))
        self.assertFalse(an.own_car_box([71.6, 265.8, 521.8, 639.0], 640, 640))    # a bus, 0.70 wide
        self.assertFalse(an.own_car_box([76.7, 29.4, 955.1, 674.6], 1024, 682))    # a lorry filling it
        self.assertFalse(an.own_car_box([241.7, 431.8, 820.6, 678.0], 1024, 682))  # a bicycle up close
        # measured values: change them only with a new measurement
        self.assertEqual((an.OWN_CAR_WIDE, an.OWN_CAR_GAP, an.OWN_CAR_TOP), (0.9, 0.03, 0.5))

    def test_each_of_the_three_conditions_is_needed(self):
        W, H = 1000, 1000
        self.assertTrue(an.own_car_box([0, 500, 900, 970], W, H))       # each exactly at its limit
        self.assertFalse(an.own_car_box([0, 500, 899, 970], W, H))      # not wide enough
        self.assertFalse(an.own_car_box([0, 500, 900, 969], W, H))      # stops short of the bottom
        self.assertFalse(an.own_car_box([0, 499, 900, 970], W, H))      # starts above the middle
        self.assertTrue(an.own_car_box([100, 500, 1000, 1000], W, H))   # it may lean to one side
        # a frame of no size has no bottom to sit on
        self.assertFalse(an.own_car_box([0, 0, 0, 0], 0, 0))
        self.assertFalse(an.own_car_box([0, 5, 9, 10], 10, 0))
        self.assertFalse(an.own_car_box([0, 5, 9, 10], 0, 10))

    def test_a_judge_that_agrees_does_not_confirm_it(self):
        car = [(2, self.CAR_AHEAD, 0.95)]
        got, said, notes = self.run_bbox([(2, self.BONNETS[0], 0.62)] + car,
                                         judge=[(2, self.BONNETS[1], 0.37)] + car)
        self.assertEqual(got, [("car", an.SCORE_REVIEW), ("car", an.SCORE_CONFIRMED)])
        self.assertIn("1 box(es) on 1 frame(s) run along the bottom of the frame", said)
        self.assertIn("boxes: 1 confirmed by a judge, 1 left for review", said)
        self.assertEqual(notes, {0: [("suspect", an.OWN_CAR)]})

    def test_without_a_judge_it_is_the_one_box_that_carries_a_score(self):
        got, said, _ = self.run_bbox([(2, self.BONNETS[2], 0.63), (2, self.CAR_AHEAD, 0.95)])
        self.assertEqual(got, [("car", an.SCORE_REVIEW), ("car", None)])
        self.assertIn("recording car", said)

    def test_it_is_not_traffic_whatever_the_detector_calls_it(self):
        got, _, _ = self.run_bbox([(7, self.BONNETS[5], 0.51)])
        self.assertEqual(got, [("truck", an.SCORE_REVIEW)])
        # two classes on one bonnet are two boxes, one frame and one note
        got, said, notes = self.run_bbox([(2, self.BONNETS[2], 0.63), (7, self.BONNETS[3], 0.40)])
        self.assertEqual(got, [("car", an.SCORE_REVIEW), ("truck", an.SCORE_REVIEW)])
        self.assertIn("2 box(es) on 1 frame(s)", said)
        self.assertEqual(notes, {0: [("suspect", an.OWN_CAR)]})

    def test_traffic_at_the_bottom_edge_is_left_alone(self):
        car = [(2, self.CAR_AHEAD, 0.95)]
        got, said, notes = self.run_bbox(car, judge=car)
        self.assertEqual(got, [("car", an.SCORE_CONFIRMED)])
        self.assertNotIn("recording car", said)
        self.assertEqual(notes, {})
        bus = [(5, [71.6, 265.8, 521.8, 639.0], 0.91)]      # it fills most of a square picture
        got, said, _ = self.run_bbox(bus, judge=bus, size=(640, 640))
        self.assertEqual(got, [("bus", an.SCORE_CONFIRMED)])
        self.assertNotIn("recording car", said)

    def test_the_shares_are_of_the_frame_the_box_is_in(self):
        # the same pixels are a bonnet on a small frame and a car on a large one
        box = [(2, [2.0, 300.0, 638.0, 356.0], 0.6)]
        self.assertEqual(self.run_bbox(box, size=(640, 360))[0], [("car", an.SCORE_REVIEW)])
        self.assertEqual(self.run_bbox(box, size=(1280, 720))[0], [("car", None)])
        # and on an upright frame the bottom is still the bottom
        tall = [(2, [2.0, 900.0, 718.0, 1270.0], 0.6)]
        self.assertEqual(self.run_bbox(tall, size=(720, 1280))[0], [("car", an.SCORE_REVIEW)])

    def test_the_frame_is_the_picture_that_was_decoded_not_its_record(self):
        # A job's compressed copy can be smaller than the size CVAT has on
        # record, and the boxes are in the pixels that were decoded.
        box = [(2, [2.0, 300.0, 638.0, 356.0], 0.6)]
        got, _, _ = self.run_bbox(box, size=(640, 360), record=(1280, 720))
        self.assertEqual(got, [("car", an.SCORE_REVIEW)])

    def test_min_agreement_still_deletes_what_no_judge_holds(self):
        got, said, notes = self.run_bbox([(2, self.BONNETS[4], 0.30)], judge=[],
                                         min_agreement=0.5)
        self.assertEqual(got, [])
        self.assertNotIn("recording car", said)     # a box that was not written is not announced
        self.assertEqual(notes, {})

    def test_the_line_for_a_run(self):
        self.assertEqual(
            an.own_car_note({9: 1, 3: 1}),
            "  2 box(es) on 2 frame(s) run along the bottom of the frame from side to side, as "
            "the recording car's own bonnet does: frame 3, 9. Scored 0.4 for review whatever "
            "the judge said. The course's box guideline has no rule for the recording car, so "
            "delete them or ask the mentor; --report lists these frames as suspect")
        many = an.own_car_note({n: 1 for n in range(40, 54)})
        self.assertIn("14 box(es) on 14 frame(s)", many)
        self.assertIn(": frame 40, 41, 42, 43, 44, 45, 46, 47, 48, 49 and 4 more. ", many)
        self.assertIn("3 box(es) on 2 frame(s)", an.own_car_note({0: 2, 7: 1}))

    def test_frames_are_named_by_their_cvat_numbers(self):
        got, said, notes = self.run_bbox([(2, self.BONNETS[0], 0.62)], number=31)
        self.assertIn("does: frame 31. ", said)
        self.assertEqual(list(notes), [31])

    def test_frame_numbers_are_listed_ten_at_a_time(self):
        self.assertEqual(an.frame_list([3, 7]), "3, 7")
        self.assertEqual(an.frame_list([]), "")
        self.assertEqual(an.frame_list(list(range(10))), "0, 1, 2, 3, 4, 5, 6, 7, 8, 9")
        self.assertEqual(an.frame_list(list(range(11))),
                         "0, 1, 2, 3, 4, 5, 6, 7, 8, 9 and 1 more")
        self.assertEqual(an.frame_list([5, 6, 7], show=2), "5, 6 and 1 more")
        # the skeleton line lists its frames the same way, to its own length
        self.assertIn(": 1, 2 and 1 more. ", an.crowded_note([1, 2, 3], show=2))

    def test_ignore_bottom_points_bbox_at_what_it_does_instead(self):
        said = an.ignore_bottom_warning("bbox", 0.12)
        self.assertIn("has no effect on task 'bbox'", said)
        self.assertTrue(said.endswith("scored for review by its place in the frame."), said)
        other = an.ignore_bottom_warning("pose", 0.12)
        self.assertNotIn("recording car", other)
        self.assertTrue(other.endswith("seg clips each mask at the line."), other)
        # bbox still does not read the flag, so it stays out of the map
        self.assertNotIn("bbox", an.IGNORE_BOTTOM)
        text = " ".join(an.build_parser(an.load_registry(), for_task="bbox").format_help().split())
        self.assertIn("bbox flags a box on the recording car's bonnet without it", text)

    def test_the_regression_still_reads_the_review_line_past_the_new_one(self):
        import regress
        car = [(2, self.CAR_AHEAD, 0.95)]
        said = self.run_bbox([(2, self.BONNETS[0], 0.62)] + car,
                             judge=[(2, self.BONNETS[1], 0.37)] + car)[1]
        self.assertIn("recording car", said)
        self.assertEqual(regress.review_check("bbox", said)[0], (1, 1))

    def test_a_report_on_a_dry_run_marks_the_frame(self):
        # End to end through the command line with the default pairing: both
        # detectors hold the bonnet box, and the report says what to do.
        import contextlib
        import io
        import os
        import shutil
        import sys
        import tempfile
        from unittest import mock
        from PIL import Image
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        Image.fromarray(np.zeros((720, 1280, 3), np.uint8)).save(os.path.join(d, "a.png"))
        report = os.path.join(d, "out", "report.md")
        both = [(2, self.BONNETS[0], 0.62), (2, self.CAR_AHEAD, 0.95)]
        err = io.StringIO()
        with mock.patch.dict(sys.modules, {"ultralytics": self.yolo(both, both)}), \
                mock.patch.object(an, "resolve_weights", lambda w, t: w), \
                contextlib.redirect_stderr(err), \
                contextlib.redirect_stdout(io.StringIO()):
            an.main(["--task", "bbox", "--images", d, "--dry-run", "--report", report])
        self.assertIn("boxes: 1 confirmed by a judge, 1 left for review", err.getvalue())
        with open(report, encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("1 frames: 0 empty, 1 suspect, 0 incomplete, 0 ok.", text)
        self.assertIn(an.OWN_CAR, text)
        self.assertIn("looks like the recording car's own bonnet", text)
        self.assertIn("so delete it or ask the mentor", text)

    def test_the_readme_quotes_the_line_a_run_prints(self):
        import os
        here = os.path.dirname(os.path.abspath(an.__file__))
        with open(os.path.join(here, "README.md"), encoding="utf-8") as fh:
            readme = fh.read()
        self.assertIn(an.own_car_note({3: 1, 9: 1}).strip(), readme)


class LaneStyle(unittest.TestCase):
    """Dashed or solid, read from the paint under a lane line.

    The Day 11 demo called a line dashed only when the lane model returned
    its dashes as separate pieces. Measured 2026-11-22 on the 59 lines it kept
    on 28 road photos, each judged by eye: it wrote solid for all 15 dashed
    lines. The share of paint between a line's first and last painted sample
    separates the two, 0.29 to 0.66 against 0.77 to 1.00, bar a line that is
    a single dash, which is flagged. The run lengths below are real lines as
    measured, in samples 2 px apart.
    """

    W, H = 400, 300
    # (runs of paint, the gaps between them)
    DASHED_FULLEST = ([22, 11, 5, 2, 3, 2], [10, 7, 3, 2, 1])            # Day 11 A01, 0.66
    DASHED_EMPTIEST = ([3, 4, 16, 19], [6, 15, 80])                      # Day 11 A15, 0.29
    SOLID_EMPTIEST = ([83, 1, 29, 3, 8, 4, 17, 2, 3, 3, 1, 10, 5, 4, 1, 1],
                      [1, 8, 4, 1, 12, 2, 5, 1, 1, 1, 1, 1, 2, 4, 7])    # a double yellow, 0.77
    SOLID_WITH_A_GAP = ([1, 3, 1, 1, 155, 14], [2, 10, 1, 1, 24])        # Day 11 A07, 48 px gap, 0.82

    def flags(self, runs, lead=0, tail=0):
        paints, gaps = runs
        out = [False] * lead
        for i, p in enumerate(paints):
            out += [True] * p + [False] * (gaps[i] if i < len(gaps) else 0)
        return out + [False] * tail

    def evidence(self, bgr, pts, road=None):
        import cv2
        import roadscene as rs
        if road is None:
            road = np.ones(bgr.shape[:2], bool)
        return rs.lane_evidence(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB), road, pts)

    def test_the_share_is_taken_between_the_first_and_last_paint(self):
        import roadscene as rs
        first, last, share = rs.paint_fill(self.flags(self.DASHED_FULLEST, lead=24))
        self.assertEqual((first, last), (24, 91))
        self.assertAlmostEqual(share, 45 / 68.0)
        # road before the first paint and after the last does not count
        for lead, tail in ((0, 0), (40, 0), (0, 40), (7, 9)):
            self.assertAlmostEqual(rs.paint_fill(self.flags(self.DASHED_FULLEST, lead, tail))[2],
                                   45 / 68.0)
        self.assertEqual(rs.paint_fill([False, True, False]), (1, 1, 1.0))
        self.assertEqual(rs.paint_fill([True, False, False, True]), (0, 3, 0.5))
        self.assertIsNone(rs.paint_fill([False] * 5))
        self.assertIsNone(rs.paint_fill([]))

    def test_the_measured_lines_fall_on_their_own_side_of_the_cut(self):
        import roadscene as rs
        for runs, want, share in ((self.DASHED_FULLEST, "dashed", 0.66),
                                  (self.DASHED_EMPTIEST, "dashed", 0.29),
                                  (self.SOLID_EMPTIEST, "solid", 0.77),
                                  (self.SOLID_WITH_A_GAP, "solid", 0.82)):
            filled = rs.paint_fill(self.flags(runs))[2]
            self.assertAlmostEqual(filled, share, places=2)
            self.assertEqual(rs.paint_style({"filled": filled, "stretch": 0.3}), (want, True))
        # measured values, and the brightness step they were measured at:
        # change any of the three only with a new measurement
        self.assertEqual((rs.DASHED_FILL, rs.ONE_DASH, rs.PAINT_STEP), (0.72, 0.11, 20.0))

    def test_the_boundaries(self):
        import roadscene as rs
        self.assertEqual(rs.paint_style({"filled": 0.7199, "stretch": 0.3}), ("dashed", True))
        self.assertEqual(rs.paint_style({"filled": 0.72, "stretch": 0.3}), ("solid", True))
        # one short stretch of paint: a solid line or a single dash
        self.assertEqual(rs.paint_style({"filled": 1.0, "stretch": 0.1099}), ("solid", False))
        self.assertEqual(rs.paint_style({"filled": 1.0, "stretch": 0.11}), ("solid", True))
        self.assertEqual(rs.paint_style({"filled": 0.9, "stretch": 0.05}), ("solid", False))
        # gaps in a short stretch are still gaps
        self.assertEqual(rs.paint_style({"filled": 0.5, "stretch": 0.05}), ("dashed", True))
        # no paint was read
        self.assertEqual(rs.paint_style({"filled": None, "stretch": None}), (None, False))
        self.assertEqual(rs.paint_style({"painted": 0.0}), (None, False))
        self.assertEqual(rs.paint_style(None), (None, False))

    def test_a_solid_and_a_dashed_line_in_a_picture(self):
        import cv2
        import roadscene as rs
        bgr = np.full((self.H, self.W, 3), 70, np.uint8)
        cv2.line(bgr, (80, 290), (80, 60), (235, 235, 235), 5)
        for top in (270, 210, 150, 90):                          # four 20 px dashes, 40 px apart
            cv2.line(bgr, (160, top + 20), (160, top), (235, 235, 235), 5)
        solid = self.evidence(bgr, [(80, 290), (80, 60)])
        dashed = self.evidence(bgr, [(160, 290), (160, 90)])
        self.assertGreater(solid["filled"], 0.97)
        self.assertEqual(rs.paint_style(solid), ("solid", True))
        self.assertTrue(0.4 < dashed["filled"] < 0.6, dashed["filled"])
        self.assertEqual(rs.paint_style(dashed), ("dashed", True))
        # a line that starts before the paint: less of it is painted, but the
        # stretch the paint covers is as full as it was
        early = self.evidence(bgr, [(80, 290), (80, 10)])
        self.assertLess(early["painted"], 0.9)
        self.assertGreater(early["filled"], 0.97)
        # the stretch is the painted length, as a share of the diagonal (500 px)
        self.assertAlmostEqual(solid["stretch"], 230 / 500.0, delta=0.02)
        self.assertAlmostEqual(early["stretch"], 230 / 500.0, delta=0.02)
        self.assertAlmostEqual(dashed["stretch"], 200 / 500.0, delta=0.02)

    def test_a_faint_mark_is_not_paint_and_a_dull_line_is(self):
        # The style is read at the same brightness step as everything else
        # about a line, 20 of L. Grey 84 on road of grey 70 is about 15
        # brighter and grey 100 about 32.
        import cv2
        import roadscene as rs
        bgr = np.full((self.H, self.W, 3), 70, np.uint8)
        cv2.line(bgr, (160, 290), (160, 90), (84, 84, 84), 5)            # a smear under the dashes
        for top in (270, 210, 150, 90):
            cv2.line(bgr, (160, top + 20), (160, top), (235, 235, 235), 5)
        cv2.line(bgr, (80, 290), (80, 60), (100, 100, 100), 5)           # a worn solid line
        dashed = self.evidence(bgr, [(160, 290), (160, 90)])
        self.assertTrue(0.4 < dashed["filled"] < 0.6, dashed["filled"])
        self.assertEqual(rs.paint_style(dashed), ("dashed", True))
        worn = self.evidence(bgr, [(80, 290), (80, 60)])
        self.assertGreater(worn["filled"], 0.97)
        self.assertEqual(rs.paint_style(worn), ("solid", True))

    def test_the_stretch_runs_from_the_first_painted_sample_to_the_last(self):
        # Paint on rows 100 to 140 and a line sampled every 2 px straight up
        # through it: 21 painted samples, 40 px from the first to the last.
        bgr = np.full((self.H, self.W, 3), 70, np.uint8)
        bgr[100:141, 198:203] = 235              # 5 px wide: the road beside is 5 px out
        ev = self.evidence(bgr, [(200, 180), (200, 60)])
        self.assertEqual(ev["filled"], 1.0)
        self.assertAlmostEqual(ev["stretch"] * 500.0, 40.0, places=3)
        self.assertAlmostEqual(ev["painted"], 21 / 61.0)

    def test_one_dash_and_bare_road(self):
        import cv2
        import roadscene as rs
        bgr = np.full((self.H, self.W, 3), 70, np.uint8)
        cv2.line(bgr, (240, 200), (240, 170), (235, 235, 235), 5)        # one 30 px dash
        dash = self.evidence(bgr, [(240, 215), (240, 160)])
        self.assertEqual(dash["filled"], 1.0)
        self.assertLess(dash["stretch"], rs.ONE_DASH)
        self.assertEqual(rs.paint_style(dash), ("solid", False))
        bare = self.evidence(bgr, [(300, 290), (300, 60)])
        self.assertEqual((bare["filled"], bare["stretch"]), (None, None))
        self.assertEqual(rs.paint_style(bare), (None, False))
        # paint with no road beside it is not read either
        nowhere = self.evidence(bgr, [(240, 215), (240, 160)], road=np.zeros((self.H, self.W), bool))
        self.assertEqual(rs.paint_style(nowhere), (None, False))

    def run_demo(self, scene=True):
        """demo_day11.run_adapters on one frame with four lines: a solid one,
        a dashed one the lane model returns as ONE piece, a single dash, and a
        solid one it returns as two pieces. Lane rows by the x they sit on."""
        import contextlib
        import io
        from unittest import mock
        import cv2
        import demo
        import demo_day11 as d11
        from PIL import Image
        bgr = np.full((self.H, self.W, 3), 70, np.uint8)
        cv2.line(bgr, (80, 290), (80, 60), (235, 235, 235), 5)
        for top in (270, 210, 150, 90):
            cv2.line(bgr, (160, top + 20), (160, top), (235, 235, 235), 5)
        cv2.line(bgr, (240, 200), (240, 170), (235, 235, 235), 5)
        cv2.line(bgr, (320, 290), (320, 60), (235, 235, 235), 5)
        pic = Image.fromarray(bgr[:, :, ::-1].copy())
        frames = [{"index": 0, "name": "f0.png", "width": self.W, "height": self.H,
                   "load": lambda: pic}]
        sem = np.full((self.H, self.W), d11.ROAD, np.uint8)

        def lane(fr, label_map, a):
            return [ck.polyline(1, 0, p) for p in (
                [(80, 290), (80, 175), (80, 60)], [(160, 290), (160, 90)],
                [(240, 215), (240, 160)],
                [(320, 290), (320, 190)], [(320, 160), (320, 60)])], {}

        def area(fr, label_map, a):
            return [ck.polygon(demo.PROBE["area/direct"], 0,
                               [(40, 299), (360, 299), (300, 40), (100, 40)])], {}
        fakes = {"lane": lane, "drivable": area, "bbox": lambda fr, label_map, a: ([], {})}
        with mock.patch.dict(an.ADAPTERS, fakes), \
                mock.patch.object(d11, "load_scene", lambda model=None: (lambda im: sem)), \
                mock.patch.object(d11, "load_judge", lambda *a: (lambda im: sem)), \
                contextlib.redirect_stderr(io.StringIO()):
            rows = d11.run_adapters(frames, bonnet=0.0, scene=scene)
        lanes = {int(round(r[3]["points"][0])): r for r in rows if r[1] == "lane"}
        return d11, frames, rows, lanes

    def test_the_demo_reads_style_from_the_paint(self):
        d11, frames, rows, lanes = self.run_demo()
        self.assertEqual(sorted(lanes), [80, 160, 240, 320])
        self.assertEqual({x: r[2]["style"] for x, r in lanes.items()},
                         {80: "solid", 160: "dashed", 240: "solid", 320: "solid"})
        # the dashed line came from the lane model in one piece
        self.assertIn("1 fragment(s) joined", lanes[160][4])
        self.assertRegex(lanes[160][4], r"; dashed: paint over [45]\d% of the stretch it covers")
        # and the solid one on the right in two, which used to make it dashed
        self.assertIn("2 fragment(s) joined", lanes[320][4])
        self.assertIn("; solid: paint over 100% of the stretch it covers", lanes[320][4])
        self.assertIn("; solid: paint over 100% of the stretch it covers", lanes[80][4])
        # a single dash is written solid and says it may not be
        self.assertTrue(lanes[240][4].endswith("; " + d11.ONE_DASH_NOTE), lanes[240][4])
        self.assertNotIn("ONE short stretch", lanes[80][4])
        gaps = "; ".join(d11.coverage(frames, rows)[0][3])
        self.assertIn("1 lane line(s) that may be one dash of a dashed line: check the style "
                      "(QC1-06)", gaps)

    def test_without_the_scene_check_the_fragments_decide_and_the_note_says_so(self):
        d11, frames, rows, lanes = self.run_demo(scene=False)
        self.assertEqual({x: r[2]["style"] for x, r in lanes.items()},
                         {80: "solid", 160: "solid", 240: "solid", 320: "dashed"})
        self.assertTrue(lanes[160][4].endswith("; style from the 1 fragment(s) alone, "
                                               "no paint was read"), lanes[160][4])
        self.assertIn("style from the 2 fragment(s) alone", lanes[320][4])
        self.assertNotIn("may be one dash", "; ".join(d11.coverage(frames, rows)[0][3]))

    def test_how_the_style_was_read_is_one_of_three_things(self):
        import demo_day11 as d11
        self.assertEqual(d11.lane_style(None, 1),
                         ("solid", "style from the 1 fragment(s) alone, no paint was read"))
        self.assertEqual(d11.lane_style(None, 3)[0], "dashed")
        self.assertEqual(d11.lane_style({"filled": None, "stretch": None}, 2)[0], "dashed")
        self.assertEqual(d11.lane_style({"filled": 0.457, "stretch": 0.3}, 1),
                         ("dashed", "dashed: paint over 46% of the stretch it covers"))
        # the paint outranks the fragments, both ways
        self.assertEqual(d11.lane_style({"filled": 0.93, "stretch": 0.3}, 2),
                         ("solid", "solid: paint over 93% of the stretch it covers"))
        self.assertEqual(d11.lane_style({"filled": 1.0, "stretch": 0.05}, 1),
                         ("solid", d11.ONE_DASH_NOTE))
        self.assertIn("check the style", d11.ONE_DASH_NOTE)


class HeadCropBox(unittest.TestCase):
    """head_box: the crop maths behind the faceskel second pass.

    A crop that is off by a little still contains the face and costs nothing;
    one that is clipped wrong, or that collapses when a single joint was seen,
    silently returns no face and looks exactly like a frame with nobody in it.
    """

    def test_the_box_is_square_and_centred_on_the_joints(self):
        x0, y0, x1, y1 = an.head_box([(100, 100), (140, 100), (120, 120)],
                                     2.0, 640, 480)
        self.assertAlmostEqual(x1 - x0, 80.0)
        self.assertAlmostEqual(y1 - y0, 80.0)
        self.assertAlmostEqual((x0 + x1) / 2, 120.0)
        self.assertAlmostEqual((y0 + y1) / 2, 110.0)

    def test_the_wider_axis_sets_the_side(self):
        # Spans above the 64 px floor, so the margin is what decides.
        x0, _, x1, _ = an.head_box([(100, 250), (200, 250)], 1.0, 640, 480)
        self.assertAlmostEqual(x1 - x0, 100.0)

    def test_a_head_at_the_edge_is_clipped_and_not_shifted_inward(self):
        x0, y0, x1, y1 = an.head_box([(10, 10), (50, 10)], 3.0, 640, 480)
        self.assertEqual((x0, y0), (0.0, 0.0))
        self.assertAlmostEqual(x1, 90.0)                     # centre 30 + 60
        self.assertAlmostEqual(y1, 70.0)                     # centre 10 + 60

    def test_one_joint_seen_still_gives_a_usable_box(self):
        x0, y0, x1, y1 = an.head_box([(300, 200)], 2.2, 640, 480)
        self.assertAlmostEqual(x1 - x0, 64.0)
        self.assertAlmostEqual(y1 - y0, 64.0)

    def test_eye_roll_reads_a_level_face_as_zero_and_folds_a_half_turn(self):
        self.assertAlmostEqual(an.eye_roll((100, 50), (140, 50)), 0.0)
        # Which eye is which must not change the answer.
        self.assertAlmostEqual(an.eye_roll((140, 50), (100, 50)), 0.0)
        self.assertAlmostEqual(an.eye_roll((100, 50), (140, 90)), 45.0)
        self.assertAlmostEqual(an.eye_roll((140, 90), (100, 50)), 45.0)

    def test_eye_roll_reads_a_face_lying_on_its_side_as_a_quarter_turn(self):
        self.assertAlmostEqual(abs(an.eye_roll((100, 50), (100, 150))), 90.0)
        self.assertAlmostEqual(an.eye_roll((100, 50), (100, 50)), 0.0)

    def test_the_rotation_used_for_a_tilted_crop_inverts_exactly(self):
        # The crop pass maps landmarks back through invertAffineTransform
        # rather than through a second copy of the trigonometry, so what
        # matters is that the round trip returns the point it started from.
        import cv2
        for angle in (-90.0, -37.5, 15.0, 90.0):
            M = cv2.getRotationMatrix2D((128.0, 96.0), angle, 1.0)
            inv = cv2.invertAffineTransform(M)
            for x, y in ((0.0, 0.0), (255.0, 191.0), (64.0, 170.0)):
                xr = M[0, 0] * x + M[0, 1] * y + M[0, 2]
                yr = M[1, 0] * x + M[1, 1] * y + M[1, 2]
                self.assertAlmostEqual(inv[0, 0] * xr + inv[0, 1] * yr + inv[0, 2],
                                       x, places=4)
                self.assertAlmostEqual(inv[1, 0] * xr + inv[1, 1] * yr + inv[1, 2],
                                       y, places=4)

    def test_the_box_never_leaves_the_frame(self):
        for pts in ([(5, 5)], [(635, 475)], [(0, 0), (639, 479)]):
            x0, y0, x1, y1 = an.head_box(pts, 2.2, 640, 480)
            self.assertTrue(0 <= x0 < x1 <= 640, pts)
            self.assertTrue(0 <= y0 < y1 <= 480, pts)


class JobFrameNumbers(unittest.TestCase):
    """A job that is not the first part of its task does not start at frame 0.

    Course server, 2026-11-18: job 1819 is frames 30-59 of task 442. Frame 0
    answered 400 "Incorrect requested frame number: 0", frame 30 answered with
    the image, and the job's 70 reference shapes sit on frames 31-56. The tool
    counted every job from 0, so it could not read the job, could not see the
    reference shapes, and would have pushed onto frames 0-29.
    """

    @staticmethod
    def _frames(start, n):
        return [{"index": i, "number": start + i, "name": "f%d" % i,
                 "width": 8, "height": 6} for i in range(n)]

    def test_numbers_start_at_the_jobs_first_frame(self):
        meta = {"start_frame": 30, "frames": [{}] * 3}
        self.assertEqual(ck.job_frame_numbers(meta), [30, 31, 32])
        self.assertEqual(ck.job_frame_numbers({"frames": [{}] * 2}), [0, 1])

    def test_a_step_filter_and_a_ground_truth_job(self):
        self.assertEqual(ck.job_frame_numbers(
            {"start_frame": 30, "frame_filter": "step=2", "frames": [{}] * 3}), [30, 32, 34])
        self.assertEqual(ck.job_frame_numbers(
            {"start_frame": 0, "included_frames": [5, 9, 12], "frames": [{}] * 3}), [5, 9, 12])

    def test_fetch_asks_for_the_jobs_own_frame_numbers(self):
        import io
        from unittest import mock
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (8, 6)).save(buf, "PNG")
        asked = []
        meta = {"start_frame": 30, "deleted_frames": [31],
                "frames": [{"name": "a", "width": 8, "height": 6}] * 3}

        def fake_get(host, path, token, binary=False):
            if path.endswith("/data/meta"):
                return meta
            asked.append(path)
            return buf.getvalue()
        with mock.patch.object(ck, "get", fake_get):
            frames = ck.fetch_frames("https://cvat.example", "t", 1819)
            frames[0]["load"]()
        self.assertEqual([(f["index"], f["number"]) for f in frames], [(0, 30), (1, 32)])
        self.assertTrue(asked[0].endswith("number=30"), asked[0])

    def test_shapes_elements_and_tracks_get_job_frame_numbers(self):
        frames = self._frames(30, 3)
        shapes = [ck.rectangle(5, 0, 1, 1, 4, 4),
                  ck.skeleton(7, 2, [ck.skeleton_element(8, 2, 1.0, 1.0)])]
        out = ck.to_job_frames(shapes, frames)
        self.assertEqual([s["frame"] for s in out], [30, 32])
        self.assertEqual(out[1]["elements"][0]["frame"], 32)
        self.assertEqual(shapes[0]["frame"], 0)              # input left alone
        t = ck.track(5, ck.close_track([ck.tracked_shape(0, "rectangle", [1, 1, 4, 4])], 3))
        mapped = ck.to_job_frames([t], frames)[0]
        self.assertEqual(mapped["frame"], 30)
        self.assertEqual([s["frame"] for s in mapped["shapes"]], [30, 31])  # marker too

    def test_an_unknown_frame_index_is_refused_not_guessed(self):
        with self.assertRaises(ValueError):
            ck.to_job_frames([ck.rectangle(5, 9, 1, 1, 4, 4)], self._frames(30, 3))

    def test_local_frames_map_to_themselves(self):
        local = [{"index": 0}, {"index": 1}]
        self.assertEqual(ck.to_job_frames([ck.rectangle(5, 1, 1, 1, 4, 4)], local)[0]["frame"], 1)

    def test_push_posts_job_frame_numbers(self):
        from unittest import mock
        sent = []
        with mock.patch.object(ck, "patch", lambda h, p, t, payload: sent.append(payload)):
            ck.push_shapes("https://cvat.example", "t", 1819,
                           [ck.rectangle(5, 1, 1, 1, 4, 4)], frames=self._frames(30, 3))
            t = ck.track(5, ck.close_track([ck.tracked_shape(0, "rectangle", [1, 1, 4, 4])], 3))
            ck.push_tracks("https://cvat.example", "t", 1819, [t], 3, frames=self._frames(30, 3))
        self.assertEqual(sent[0]["shapes"][0]["frame"], 31)
        self.assertEqual([s["frame"] for s in sent[1]["tracks"][0]["shapes"]], [30, 31])

    def test_the_dimension_comes_from_the_job_not_the_task(self):
        import urllib.error
        from unittest import mock
        asked = []

        def fake_get(host, path, token, binary=False):
            asked.append(path)
            if path.startswith("/api/tasks/"):
                raise urllib.error.HTTPError(path, 403, "Forbidden", {}, None)
            return {"id": 1819, "task_id": 442, "dimension": "2d"}
        with mock.patch.object(ck, "get", fake_get):
            self.assertEqual(ck.job_dimension("https://cvat.example", "t", 1819), "2d")
        self.assertEqual(asked, ["/api/jobs/1819"])

    def test_frames_selector_takes_the_numbers_cvat_shows(self):
        import contextlib
        import io
        frames = self._frames(30, 4)
        self.assertEqual([f["number"] for f in an.frames_wanted(frames, [31, 33])], [31, 33])
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as e:
                an.frames_wanted(frames, [1])
        self.assertIn("30..33", str(e.exception))

    def test_main_skips_reference_frames_and_pushes_to_the_right_frames(self):
        import contextlib
        import io
        from unittest import mock
        frames = [dict(f, load=lambda: None) for f in self._frames(30, 4)]
        seen, posted = [], []

        def adapter(fr, label_map, a):
            seen.extend(f["number"] for f in fr)
            return [ck.rectangle(label_map["car"], f["index"], 1, 1, 4, 4) for f in fr], {}
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(an.ck, "token_for", lambda h, u: "t"), \
                mock.patch.object(an.ck, "job_dimension", lambda h, t, j: "2d"), \
                mock.patch.object(an.ck, "fetch_frames", lambda *a, **k: frames), \
                mock.patch.object(an.ck, "label_ids", lambda h, t, j: {"car": 5}), \
                mock.patch.object(an.ck, "annotated_frames", lambda h, t, j: {31}), \
                mock.patch.object(an.ck, "get", lambda *a, **k: {"shapes": []}), \
                mock.patch.object(an.ck, "LEDGER_DIR", tmp.name), \
                mock.patch.object(an.ck, "patch", lambda h, p, t, payload: posted.append(payload)), \
                mock.patch.object(an.ck, "verify_push", lambda h, t, j: "ok"), \
                mock.patch.dict(an.ADAPTERS, {"bbox": adapter}), \
                contextlib.redirect_stderr(io.StringIO()):
            an.main(["--task", "bbox", "--job", "1819", "--host", "http://localhost:8080",
                     "--model", "yolo11n.pt", "--ensemble", "", "--skip-annotated", "--push"])
        self.assertEqual(seen, [30, 32, 33])                       # 31 holds reference work
        self.assertEqual([s["frame"] for s in posted[0]["shapes"]], [30, 32, 33])
        self.assertEqual({s["source"] for s in posted[0]["shapes"]}, {"manual"})

    def test_main_pushes_tracks_to_the_right_frames(self):
        import contextlib
        import io
        from unittest import mock
        frames = [dict(f, load=lambda: None) for f in self._frames(30, 4)]
        posted = []

        def adapter(fr, label_map, a):
            shapes = [ck.tracked_shape(i, "rectangle", [1, 1, 4, 4]) for i in (0, 1)]
            return [ck.track(label_map["car"], ck.close_track(shapes, len(fr)))], {}
        with mock.patch.object(an.ck, "token_for", lambda h, u: "t"), \
                mock.patch.object(an.ck, "job_dimension", lambda h, t, j: "2d"), \
                mock.patch.object(an.ck, "fetch_frames", lambda *a, **k: frames), \
                mock.patch.object(an.ck, "label_ids", lambda h, t, j: {"car": 5}), \
                mock.patch.object(an.ck, "patch", lambda h, p, t, payload: posted.append(payload)), \
                mock.patch.object(an.ck, "verify_push", lambda h, t, j: "ok"), \
                mock.patch.object(an.ck, "verify_tracks", lambda h, t, j: "ok"), \
                mock.patch.dict(an.ADAPTERS, {"tracking": adapter}), \
                contextlib.redirect_stderr(io.StringIO()):
            an.main(["--task", "tracking", "--job", "1819", "--host", "http://localhost:8080",
                     "--model", "yolo11n.pt", "--push"])
        track = posted[0]["tracks"][0]
        self.assertEqual(track["source"], "manual")
        self.assertEqual(track["frame"], 30)
        self.assertEqual([s["frame"] for s in track["shapes"]], [30, 31, 32])  # 32: outside


class GuidelineSides(PoseHiddenJoints):
    """HumanPose-17 guideline: R points (even sublabels) on the image's right,
    L points (odd) on its left, for every pose. The harness person has every
    left_* joint at a SMALLER x than its right_* twin, the side-view case."""

    def _skel(self, person, **kw):
        shapes, _ = self._run("skeleton", [person], **kw)
        self.assertEqual(len(shapes), 1)
        return {e["label_id"] - 10000: e for e in shapes[0]["elements"]}

    def test_pure_swap_keep_tie_and_flags_travel(self):
        pts = [(float(j), 0.0) for j in range(17)]
        pts[13], pts[14] = (50.0, 1.0), (50.0, 2.0)          # a tie
        pts[15], pts[16] = (90.0, 3.0), (10.0, 4.0)          # already right
        seen = [j % 2 == 1 for j in range(17)]
        out, ok = an.image_sides(pts, seen)
        self.assertEqual(out[1], (2.0, 0.0))
        self.assertEqual(out[2], (1.0, 0.0))
        self.assertEqual((ok[1], ok[2]), (False, True))
        self.assertEqual((out[13], out[14]), ((50.0, 1.0), (50.0, 2.0)))
        self.assertEqual((out[15], out[16]), ((90.0, 3.0), (10.0, 4.0)))
        self.assertEqual(out[0], (0.0, 0.0))
        self.assertEqual(pts[1], (1.0, 0.0))                 # input untouched

    def test_every_pair_puts_the_r_point_on_the_right_by_default(self):
        el = self._skel(self._person())
        # Spelled out, not read from the code under test: eyes, ears,
        # shoulders, elbows, wrists, hips, knees, ankles.
        pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
        self.assertEqual(len(pairs), 8)
        for l, r in pairs:
            self.assertGreater(el[l]["points"][0], el[r]["points"][0])

    def test_model_keeps_the_anatomical_order(self):
        import types
        xy, _ = self._person()
        shapes, _ = self._run("skeleton", [self._person()])
        a_el = {e["label_id"] - 10000: e for e in shapes[0]["elements"]}
        # Re-run with sides=model through the same harness.
        orig = self._run

        def run_model(task, people, **kw):
            import contextlib, io, sys
            from unittest import mock
            a = types.SimpleNamespace(model="pose.pt", trust_weights=False,
                                      ensemble=[], point_label="person",
                                      skeleton_label="person", conf=0.25,
                                      kp_tol=0.25, min_agreement=0.0,
                                      kp_conf=0.5, min_joints=5,
                                      hidden="outside", sides="model")
            frames = [{"index": 0, "name": "stub.png", "width": 400,
                       "height": 300,
                       "load": lambda: np.zeros((300, 400, 3), np.uint8)}]
            with mock.patch.dict(sys.modules, {"ultralytics": self._yolo(people)}),                     mock.patch.object(an, "resolve_weights", lambda w, t: w),                     contextlib.redirect_stderr(io.StringIO()):
                return an.ADAPTERS[task](frames, {"person": 7}, a)
        shapes, _ = run_model("skeleton", [self._person()])
        el = {e["label_id"] - 10000: e for e in shapes[0]["elements"]}
        for j in range(17):
            self.assertEqual(el[j]["points"][:2], [float(xy[j][0]), float(xy[j][1])])
        self.assertNotEqual(el[1]["points"], a_el[1]["points"])

    def test_a_hidden_joint_keeps_its_flag_when_it_changes_side(self):
        # left_eye (1) unseen; it has the smaller x, so it moves to slot 2.
        el = self._skel(self._person(hidden=(1,)))
        self.assertTrue(el[2]["outside"])
        self.assertFalse(el[1]["outside"])


class DriverFaceOnly(unittest.TestCase):
    """Face Landmark-50 guideline, section 4: with more than one face in the
    frame, annotate only the driver's. Job 2007 frame 0 got two."""

    @staticmethod
    def _face(cx, cy, half):
        import types
        # 478 normalised landmarks on a ring of the given size, image 1000x1000.
        return [types.SimpleNamespace(
            x=(cx + half * math.cos(2 * math.pi * i / 478)) / 1000.0,
            y=(cy + half * math.sin(2 * math.pi * i / 478)) / 1000.0)
            for i in range(478)]

    def _run(self, groups):
        import contextlib, io, types
        from unittest import mock

        class Det:
            def detect(self, image):
                return types.SimpleNamespace(face_landmarks=groups)
        mp = types.SimpleNamespace(Image=lambda image_format, data: data,
                                   ImageFormat=types.SimpleNamespace(SRGB=1))
        a = types.SimpleNamespace(point_table=an.FACE50, max_subjects=10,
                                  face_conf=0.3, head_crop=False, face_upscale=1)
        labels = {lab: 900 + i for i, lab in enumerate(sorted(an.FACE50))}
        frames = [{"index": 0, "name": "stub.png", "width": 1000, "height": 1000,
                   "load": lambda: __import__("PIL.Image").Image.new("RGB", (1000, 1000))}]
        err = io.StringIO()
        with mock.patch.object(an, "_mp_landmarker", lambda *k, **kw: (mp, Det())),                 contextlib.redirect_stderr(err):
            shapes, _ = an.adapter_face_skeleton(frames, labels, a)
        return shapes, err.getvalue()

    def test_pure_largest_wins_and_empty_is_none(self):
        small = [(0, 0), (10, 10)]
        big = [(100, 100), (200, 220)]
        self.assertEqual(an.driver_face([small, big]), big)
        self.assertEqual(an.driver_face([big, small]), big)
        self.assertIsNone(an.driver_face([]))
        wide_thin = [(0, 0), (100, 10)]         # area 1000, the wider one
        square = [(0, 0), (50, 50)]             # area 2500, the larger one
        self.assertEqual(an.driver_face([wide_thin, square]), square)

    def test_two_faces_give_one_set_of_seven_from_the_larger(self):
        shapes, err = self._run([self._face(300, 300, 40), self._face(600, 500, 120)])
        self.assertEqual(len(shapes), 7)
        xs = [e["points"][0] for s in shapes for e in s["elements"]]
        self.assertGreater(min(xs), 470)          # all on the big face at 600 +- 120
        self.assertIn("1 more face(s) on frame(s) [0] were left out", err)

    def test_one_face_is_untouched_and_says_nothing(self):
        shapes, err = self._run([self._face(300, 300, 40)])
        self.assertEqual(len(shapes), 7)
        self.assertNotIn("left out", err)


# ---------------------------------------------------------------------------
# lidar3d: CenterPoint on a point-cloud job, track3d's tracks, the 3D adapter
# ---------------------------------------------------------------------------

def _pcd(points, mode="binary"):
    """The bytes of a .pcd file holding (x, y, z, intensity) rows."""
    pts = np.asarray(points, np.float32).reshape(-1, 4)
    head = ("# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\n"
            "TYPE F F F F\nCOUNT 1 1 1 1\nWIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
            "POINTS %d\nDATA %s\n" % (len(pts), len(pts), mode)).encode("ascii")
    if mode == "binary":
        return head + pts.tobytes()
    return head + "".join("%r %r %r %r\n" % tuple(float(v) for v in p)
                          for p in pts).encode("ascii")


def _box(label, x, y, score=0.8, z=-1.0, size=(4.5, 1.9, 1.6), yaw=0.0):
    """One detector box as lidar3d.detect returns it."""
    return {"label": label, "score": score, "centre": (x, y, z), "size": size,
            "yaw": yaw, "velocity": (0.0, 0.0)}


class LidarInput(unittest.TestCase):
    """What lidar3d reads and the parts of decoding that are not layers."""

    def test_binary_and_ascii_give_the_same_points(self):
        import lidar3d
        pts = [(1.5, -2.25, 0.5, 7.0), (10.0, 20.0, -1.75, 255.0)]
        for mode in ("binary", "ascii"):
            np.testing.assert_allclose(lidar3d.read_pcd(_pcd(pts, mode)),
                                       np.array(pts, np.float32), err_msg=mode)
            self.assertEqual(lidar3d.declared_points(_pcd(pts, mode)), 2)

    def test_a_cloud_without_intensity_reads_zero_for_it(self):
        import lidar3d
        blob = (b"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                b"WIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA binary\n"
                + np.array([1, 2, 3], np.float32).tobytes())
        np.testing.assert_allclose(lidar3d.read_pcd(blob), [[1, 2, 3, 0]])

    def test_points_that_are_not_finite_are_left_out(self):
        import lidar3d
        got = lidar3d.read_pcd(_pcd([(1, 1, 1, 1), (np.nan, 0, 0, 0), (2, 2, 2, 2)]))
        np.testing.assert_allclose(got, [[1, 1, 1, 1], [2, 2, 2, 2]])

    def test_pillars_numbered_by_first_point_keep_their_first_points(self):
        import lidar3d
        pts = np.array([[0.05, 0.05, 0, 1, 0], [10.1, 10.1, 0, 2, 0],
                        [0.1, 0.1, 1, 3, 0], [0.15, 0.15, 2, 4, 0]], np.float32)
        vox, coords, counts = lidar3d.voxelize(pts, max_points=2)
        self.assertEqual(list(counts), [2, 1])          # the first pillar keeps 2 of 3
        np.testing.assert_allclose(vox[0, :, 3], [1, 3])  # in their own order
        self.assertEqual(list(coords[0]), [0, 256, 256])  # z, y, x: (0.05 + 51.2) / 0.2
        self.assertEqual(list(coords[1]), [0, 306, 306])  # (10.1 + 51.2) / 0.2

    def test_points_past_the_range_and_pillars_past_the_cap_are_dropped(self):
        import lidar3d
        pts = np.array([[60.0, 0, 0, 9, 0], [0.05, 0.05, 0, 1, 0], [10.1, 10.1, 0, 2, 0]],
                       np.float32)
        vox, coords, counts = lidar3d.voxelize(pts)
        self.assertEqual(len(vox), 2)                    # 60 m is outside +-51.2 m
        vox, coords, counts = lidar3d.voxelize(pts, max_voxels=1)
        self.assertEqual((len(vox), float(vox[0, 0, 3])), (1, 1.0))

    def test_circle_nms_compares_the_squared_distance(self):
        import lidar3d
        xy = np.array([[0, 0, 0.9], [1.5, 0, 0.8], [3.0, 0, 0.7]], float)
        self.assertEqual(lidar3d.circle_nms(xy, 4.0), [0, 2])   # radius 2 m drops 1.5 m
        self.assertEqual(lidar3d.circle_nms(xy, 2.0), [0, 1, 2])  # radius 1.41 m keeps it
        self.assertEqual(lidar3d.circle_nms(xy, 2.0, post_max=2), [0, 1])

    def test_corners_start_front_left_and_go_counter_clockwise(self):
        import lidar3d
        got = lidar3d.box_corners_xy((10, 0), (4, 2), math.pi / 2)   # facing +y
        np.testing.assert_allclose(got, [(9, 2), (9, -2), (11, -2), (11, 2)], atol=1e-9)

    def _maps(self, n_cls, peak, H=8, W=8):
        import torch
        heat = torch.full((1, n_cls, H, W), -10.0)
        c, y, x = peak
        heat[0, c, y, x] = 4.0
        reg = torch.zeros(1, 2, H, W)
        reg[0, :, y, x] = torch.tensor([0.5, 0.25])
        hei = torch.zeros(1, 1, H, W)
        hei[0, 0, y, x] = -0.9
        dim = torch.zeros(1, 3, H, W)
        dim[0, :, y, x] = torch.log(torch.tensor([4.5, 1.9, 1.6]))
        rot = torch.zeros(1, 2, H, W)
        rot[0, :, y, x] = torch.tensor([1.0, 0.0])        # sin, cos: yaw pi / 2
        return {"heatmap": heat, "reg": reg, "height": hei, "dim": dim, "rot": rot,
                "vel": torch.zeros(1, 2, H, W)}

    def test_decode_puts_a_peak_where_its_maps_say(self):
        import lidar3d
        boxes, scores, cls = lidar3d.decode_task(self._maps(1, (0, 3, 5)), 0)
        self.assertEqual(len(boxes), 1)
        x = (5 + 0.5) * 4 * 0.2 - 51.2
        y = (3 + 0.25) * 4 * 0.2 - 51.2
        np.testing.assert_allclose(boxes[0][:7], [x, y, -0.9, 4.5, 1.9, 1.6, math.pi / 2],
                                   rtol=1e-5, atol=1e-5)
        self.assertEqual(lidar3d.CLASSES[int(cls[0])], "car")
        self.assertAlmostEqual(float(scores[0]), 1 / (1 + math.exp(-4.0)), places=5)

    def test_decode_numbers_a_later_task_s_classes_after_the_earlier_ones(self):
        import lidar3d
        _, _, cls = lidar3d.decode_task(self._maps(2, (1, 2, 2)), 4)   # motorcycle, bicycle
        self.assertEqual(lidar3d.CLASSES[int(cls[0])], "bicycle")

    def test_weights_that_are_missing_or_not_the_published_file_are_refused(self):
        import os
        import tempfile
        import lidar3d
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.pth")
            with open(p, "wb") as fh:
                fh.write(b"not a checkpoint")
            with self.assertRaises(SystemExit) as e:
                lidar3d.load_model(p)
            self.assertIn("not a known checkpoint", str(e.exception))
            with self.assertRaises(SystemExit) as e:
                lidar3d.load_model(os.path.join(d, "missing.pth"))
            self.assertIn("24.2 MB", str(e.exception))
            for name in (lidar3d.WEIGHTS_FT, lidar3d.WEIGHTS_FT_PREV):   # the fine-tuned files have no URL
                with self.assertRaises(SystemExit) as e:
                    lidar3d.load_model(os.path.join(d, name))
                self.assertIn("cannot be downloaded", str(e.exception))

    def test_a_missing_fine_tune_falls_back_to_an_earlier_file(self):
        import os
        import tempfile
        import lidar3d
        with tempfile.TemporaryDirectory() as d:
            ft, pub = os.path.join(d, lidar3d.WEIGHTS_FT), os.path.join(d, lidar3d.WEIGHTS)
            prev = os.path.join(d, lidar3d.WEIGHTS_FT_PREV)
            self.assertEqual(lidar3d.choose_weights(ft), (ft, None))      # none there: load_model says why
            open(pub, "wb").close()
            path, note = lidar3d.choose_weights(ft)
            self.assertEqual(path, pub)
            self.assertIn("published", note)
            open(prev, "wb").close()                                      # the earlier fine-tune comes first
            path, note = lidar3d.choose_weights(ft)
            self.assertEqual(path, prev)
            self.assertIn("earlier fine-tuned", note)
            open(ft, "wb").close()
            self.assertEqual(lidar3d.choose_weights(ft), (ft, None))      # there: used as given
            other = os.path.join(d, "other.pth")
            self.assertEqual(lidar3d.choose_weights(other), (other, None))
        self.assertEqual(set(lidar3d.PINNED), {lidar3d.WEIGHTS_SHA256, lidar3d.WEIGHTS_FT_SHA256,
                                               lidar3d.WEIGHTS_FT_PREV_SHA256})
        # The fallback starts only from the registry's default, so both must name the same file.
        self.assertEqual(os.path.basename(an.load_registry()["lidar3d"]["default_model"]), lidar3d.WEIGHTS_FT)

    def test_each_set_of_weights_gets_its_own_floors(self):
        import lidar3d
        import track3d as T
        self.assertEqual(T.floors_for(lidar3d.WEIGHTS_SHA256), T.MIN_SCORE_PUBLISHED)
        self.assertEqual(T.floors_for(lidar3d.WEIGHTS_FT_SHA256), T.MIN_SCORE)
        self.assertEqual(T.floors_for(lidar3d.WEIGHTS_FT_PREV_SHA256), T.MIN_SCORE)
        self.assertEqual(T.floors_for(None), T.MIN_SCORE)                 # a model without the tag
        floors = T.floors_for(None)
        floors["vehicle"] = 0.99                                          # a copy, not the constant
        self.assertEqual(T.MIN_SCORE["vehicle"], 0.60)


class LidarCheckpoint(unittest.TestCase):
    """The real network on the first sweep of the job 2801 fixture. The car
    right behind the recording car (track 0, judged right by eye) has to come
    out where the measured run found it: car, score 0.821, centre (-0.12,
    -8.57). Skipped where the weights or the fixture are not on this machine."""

    def test_the_car_behind_is_found_where_it_was_measured(self):
        import os
        import lidar3d
        here = os.path.dirname(os.path.abspath(an.__file__))
        w = os.path.join(here, "models", lidar3d.WEIGHTS)
        f = os.path.join(here, "fixtures", "lidar2801", "G07-M1-A-000001.pcd")
        if not (os.path.exists(w) and os.path.exists(f)):
            self.skipTest("no checkpoint or no lidar2801 fixture here")
        with open(f, "rb") as fh:
            cloud = lidar3d.read_pcd(fh.read())
        boxes = lidar3d.detect(lidar3d.load_model(w, "cpu"), cloud, "cpu")
        best = min(boxes, key=lambda b: math.hypot(b["centre"][0] + 0.12, b["centre"][1] + 8.57))
        self.assertEqual(best["label"], "car")
        self.assertLess(math.hypot(best["centre"][0] + 0.12, best["centre"][1] + 8.57), 0.05)
        self.assertAlmostEqual(best["score"], 0.821, delta=0.03)

    def find_the_car(self, name, sha, centre, score):
        import os
        import lidar3d
        here = os.path.dirname(os.path.abspath(an.__file__))
        w = os.path.join(here, "models", name)
        f = os.path.join(here, "fixtures", "lidar2801", "G07-M1-A-000001.pcd")
        if not (os.path.exists(w) and os.path.exists(f)):
            self.skipTest("no %s or no lidar2801 fixture here" % name)
        with open(f, "rb") as fh:
            cloud = lidar3d.read_pcd(fh.read())
        model = lidar3d.load_model(w, "cpu")
        self.assertEqual(model.weights_sha256, sha)
        boxes = lidar3d.detect(model, cloud, "cpu")
        best = min(boxes, key=lambda b: math.hypot(b["centre"][0] - centre[0], b["centre"][1] - centre[1]))
        self.assertEqual(best["label"], "car")
        self.assertLess(math.hypot(best["centre"][0] - centre[0], best["centre"][1] - centre[1]), 0.05)
        self.assertAlmostEqual(best["score"], score, delta=0.03)

    def test_the_fine_tuned_weights_find_the_same_car(self):
        # Measured 2026-12-01 with the default, fine-tuned on keyframes and the
        # sweeps between them: car, score 0.823, centre (-0.16, -8.57), 0.024 m
        # from the keyframe-only fine-tune's box.
        import lidar3d
        self.find_the_car(lidar3d.WEIGHTS_FT, lidar3d.WEIGHTS_FT_SHA256, (-0.16, -8.57), 0.823)

    def test_the_earlier_fine_tune_still_finds_it(self):
        # The fallback (lidar3d.WEIGHTS_FT_PREV), measured 2026-11-30: car, score
        # 0.818, centre (-0.14, -8.58), 0.025 m from the published model's box.
        import lidar3d
        self.find_the_car(lidar3d.WEIGHTS_FT_PREV, lidar3d.WEIGHTS_FT_PREV_SHA256, (-0.14, -8.58), 0.818)


class TrackerMotion(unittest.TestCase):
    """How track3d works out where the recording car went."""

    @staticmethod
    def _world():
        rng = np.random.default_rng(0)
        wall1 = np.c_[np.linspace(-30, 30, 600), np.full(600, 15.0)]
        wall2 = np.c_[np.full(400, -12.0), np.linspace(-25, 15, 400)]
        return np.vstack([wall1, wall2, rng.uniform(-35, 35, (80, 2))])

    def _sweep(self, pose):
        """The world (standing at z 0) and a ground disc (z -1.8) as a sensor
        at `pose` would see them."""
        import track3d as T
        xy = T.apply(np.linalg.inv(pose), self._world())
        rng = np.random.default_rng(1)
        r, a = rng.uniform(3.5, 19, 2000), rng.uniform(0, 2 * np.pi, 2000)
        ground = np.c_[r * np.cos(a), r * np.sin(a), np.full(2000, -1.8), np.zeros(2000)]
        tall = np.c_[xy, np.zeros((len(xy), 2))]
        return np.vstack([ground, tall]).astype(np.float32)

    def test_align_recovers_a_known_motion(self):
        import track3d as T
        dst = self._world()
        truth = T.rigid(0.05, 1.2, -0.8)
        got, share, _ = T.align(T.apply(np.linalg.inv(truth), dst), dst)
        np.testing.assert_allclose(got, truth, atol=1e-3)
        self.assertGreater(share, 0.9)

    def test_coarse_shift_finds_a_pure_shift_to_a_cell(self):
        import track3d as T
        dst = self._world()
        dx, dy = T.coarse_shift(dst - np.array([3.0, -2.0]), dst)
        self.assertLessEqual(abs(dx - 3.0), 0.25)
        self.assertLessEqual(abs(dy + 2.0), 0.25)

    def test_a_weak_first_step_is_retried_from_the_next_step(self):
        # Job 2852's case with a stand-in for the alignment: from standing
        # still the first step slides (12% matched); started from the second
        # step's motion it fits (53%). A retry that is no better is not kept.
        from unittest import mock
        import track3d as T
        good = T.rigid(-0.1, 0.4, 2.6)

        def align(src, dst, init=(0.0, 0.0, 0.0), iters=40):
            if init[2] > 1.0:                         # started from a moving step
                return good, 0.53, 0.16
            return (T.rigid(0.0, 0.0, 0.85), 0.12, 0.19) if dst == "s0" else (good, 0.50, 0.16)
        with mock.patch.object(T, "structure", lambda c: c), \
                mock.patch.object(T, "coarse_shift", lambda a, b: (0.0, 0.0)), \
                mock.patch.object(T, "align", align):
            poses, fits = T.sequence_poses(["s0", "s1", "s2"])
        self.assertEqual([round(f[0], 2) for f in fits], [1.0, 0.53, 0.5])
        np.testing.assert_allclose(poses[1], good)

        def no_better(src, dst, init=(0.0, 0.0, 0.0), iters=40):
            if dst == "s0":
                return (T.rigid(0.0, 0.0, 0.85), 0.52 if init[2] > 1.0 else 0.51, 0.19)
            return good, 0.50, 0.16
        with mock.patch.object(T, "structure", lambda c: c), \
                mock.patch.object(T, "coarse_shift", lambda a, b: (0.0, 0.0)), \
                mock.patch.object(T, "align", no_better):
            _, fits = T.sequence_poses(["s0", "s1", "s2"])
        self.assertEqual(round(fits[1][0], 2), 0.51)          # +0.01 is within the +0.02 rule

    def test_poses_compose_into_the_first_sweep_frame(self):
        # Within 0.3 m and 0.01 rad. Measured here: 0.13 m then 0.20 m, as the
        # alignment of thinned-out structure drifts about 0.1 m a step; job
        # 2801's standing objects scattered 0.23 m (median). A composition
        # that is wrong (a step inverted, or not chained) is metres off.
        import track3d as T
        step = T.rigid(0.02, 0.8, 4.0)
        truth = [np.eye(3), step, step @ step]
        poses, fits = T.sequence_poses([self._sweep(p) for p in truth])
        for got, want in zip(poses, truth):
            self.assertLess(math.hypot(*(got[:2, 2] - want[:2, 2])), 0.3)
            self.assertLess(abs(math.atan2(got[1, 0], got[0, 0])
                                - math.atan2(want[1, 0], want[0, 0])), 0.01)
        self.assertGreater(min(s for s, _ in fits[1:]), 0.5)


class TrackerLinking(unittest.TestCase):
    """track3d.link and what it says about each track."""

    @staticmethod
    def _still(n):
        return [np.eye(3)] * n

    def test_a_parked_car_seen_from_a_moving_car_is_one_track_standing_still(self):
        import track3d as T
        steps = [0.0, 2.0, 6.0, 12.0, 20.0]                  # the recording car speeds up
        poses = [T.rigid(0.0, 0.0, y) for y in steps]
        frames = [[_box("car", 3.0, 30.0 - y)] for y in steps]
        tracks = T.link(frames, poses)
        self.assertEqual(len(tracks), 1)
        world = np.array([w for _, _, w, _ in tracks[0]["items"]])
        np.testing.assert_allclose(world, [[3.0, 30.0]] * 5, atol=1e-9)

    def test_a_van_seen_as_car_and_truck_in_every_sweep_is_one_track(self):
        # CenterPoint's car and truck heads each keep their own box, so one van
        # comes out twice in a sweep; before 2026-11-26 that was two tracks.
        import track3d as T
        frames = [[_box("car", 5.0, 10.0, score=0.6),
                   _box("truck", 5.2, 10.1, score=0.45, size=(5.0, 2.0, 2.0), yaw=0.05)]] * 5
        tracks = T.link(frames, self._still(5))
        self.assertEqual(len(tracks), 1)
        self.assertEqual([b["label"] for _, b, _, _ in tracks[0]["items"]], ["car"] * 5)

    def test_two_cars_parked_side_by_side_stay_two_tracks(self):
        import track3d as T
        frames = [[_box("car", 0.0, 10.0), _box("car", 0.0, 12.1)]] * 4   # 1.9 m wide, 0.2 m apart
        self.assertEqual(len(T.link(frames, self._still(4))), 2)

    def test_one_box_per_object_keeps_the_best_box_in_each_group(self):
        import track3d as T
        car = _box("car", 0.0, 0.0, score=0.5)
        truck = _box("truck", 0.3, 0.0, score=0.7)
        walker = _box("pedestrian", 0.0, 0.0, score=0.9, size=(0.7, 0.7, 1.7))
        cone = _box("traffic_cone", 0.0, 0.0, score=0.3, size=(0.4, 0.4, 0.8))
        far = _box("car", 20.0, 0.0, score=0.4)
        self.assertEqual(T.one_box_per_object([car, truck, walker, cone, far]),
                         [truck, walker, cone, far])
        self.assertAlmostEqual(T.footprint_iou(car, car), 1.0)
        self.assertEqual(T.footprint_iou(car, far), 0.0)
        # a quarter-turn box over the same centre overlaps 1.9*1.9 of the 4.5*1.9 sides
        turned = dict(car, yaw=math.pi / 2)
        self.assertAlmostEqual(T.footprint_iou(car, turned), 1.9 / (2 * 4.5 - 1.9), places=6)

    def test_groups_never_link_across(self):
        import track3d as T
        frames = [[_box("car", 0, 10), _box("pedestrian", 0, 10, size=(0.7, 0.7, 1.7))]] * 3
        tracks = T.link(frames, self._still(3))
        self.assertEqual(sorted(t["group"] for t in tracks), ["pedestrian", "vehicle"])

    def test_a_track_bridges_five_missed_frames_and_not_six(self):
        import track3d as T
        five = [[_box("car", 0, 10)]] * 2 + [[]] * 5 + [[_box("car", 0, 10)]]
        six = [[_box("car", 0, 10)]] * 2 + [[]] * 6 + [[_box("car", 0, 10)]]
        self.assertEqual(len(T.link(five, self._still(len(five)))), 1)
        self.assertEqual(len(T.link(six, self._still(len(six)))), 2)

    def test_a_track_starts_at_start_and_goes_on_down_to_floor(self):
        import track3d as T
        frames = [[_box("car", 0, 10, score=s)] for s in (0.2, 0.35, 0.2, 0.16, 0.1)]
        tracks = T.link(frames, self._still(5))
        self.assertEqual([k for k, _, _, _ in tracks[0]["items"]], [1, 2, 3])
        self.assertEqual(len(tracks), 1)

    def test_speed_comes_from_the_track_not_the_detector(self):
        import track3d as T
        frames = [[_box("car", 0.0, 5.0 * k)] for k in range(4)]    # 10 m/s, detector says 0
        tracks = T.link(frames, self._still(4))
        self.assertEqual(len(tracks), 1)
        np.testing.assert_allclose(tracks[0]["velocity"], [0.0, 10.0])

    def test_the_gate_widens_with_length_and_with_the_gap(self):
        import track3d as T
        one = {"items": [(4, _box("car", 0, 0), None, 0.0)]}
        two = {"items": [(3, _box("car", 0, 0), None, 0.0), (4, _box("car", 0, 0), None, 0.0)]}
        long_ = {"items": two["items"][:1] + [(4, _box("trailer", 0, 0, size=(12.6, 2.5, 4)), None, 0.0)]}
        self.assertAlmostEqual(T.gate(one, "vehicle", 5), 8.0)
        self.assertAlmostEqual(T.gate(one, "vehicle", 8), 16.0)       # sqrt(4) frames on
        self.assertAlmostEqual(T.gate(two, "vehicle", 5), 4.0)
        self.assertAlmostEqual(T.gate(long_, "vehicle", 5), 6.3)      # half of 12.6 m

    def test_class_by_summed_score_and_size_by_weighted_median(self):
        import track3d as T
        items = [(0, _box("car", 0, 0, score=0.9, size=(4.0, 1.8, 1.5)), None, 0.0),
                 (1, _box("truck", 0, 0, score=0.5, size=(5.0, 2.0, 1.9)), None, 0.0),
                 (2, _box("truck", 0, 0, score=0.5, size=(4.4, 1.9, 1.7)), None, 0.0)]
        self.assertEqual(T.track_class(items), "truck")                # 1.0 against 0.9
        self.assertEqual(T.locked_size(items), (4.4, 1.9, 1.7))

    def test_moving_needs_three_metres_more_than_its_length_and_some_speed(self):
        import track3d as T

        def items(dist, frames, length=4.5):
            b = _box("car", 0, 0, size=(length, 1.9, 1.6))
            return [(0, b, (0.0, 0.0), 0.0), (frames, b, (0.0, dist), 0.0)]
        self.assertFalse(T.moving(items(2.9, 1)))
        self.assertTrue(T.moving(items(3.5, 1)))
        self.assertFalse(T.moving(items(5.0, 1, length=12.0)))        # under 0.6 x 12 m
        self.assertFalse(T.moving(items(3.5, 10)))                    # 0.7 m/s

    def test_a_standing_track_gets_one_yaw_pointed_the_majority_way(self):
        import track3d as T
        b = [_box("car", 0, 0, score=s) for s in (0.9, 0.3, 0.8)]
        items = [(k, b[k], (0.0, 0.0), y) for k, y in enumerate((0.1, 0.1 + math.pi, 0.12))]
        got = T.heading(items)
        self.assertEqual(len(set(round(y, 9) for y in got)), 1)
        self.assertAlmostEqual(got[0], 0.11, delta=0.02)

    def test_a_moving_track_is_turned_to_point_where_it_goes(self):
        import track3d as T
        b = _box("car", 0, 0)
        items = [(k, b, (5.0 * k, 0.0), y) for k, y in enumerate((math.pi, math.pi, 0.0))]
        for y in T.heading(items):
            self.assertAlmostEqual(math.cos(y), 1.0, places=6)

    def test_a_barrier_s_long_side_becomes_its_length(self):
        import track3d as T
        size, yaws = T.long_side_first((0.2, 2.4, 1.0), [0.0])
        self.assertEqual(size, (2.4, 0.2, 1.0))
        self.assertAlmostEqual(yaws[0], math.pi / 2)
        self.assertEqual(T.long_side_first((2.4, 0.2, 1.0), [0.3]), ((2.4, 0.2, 1.0), [0.3]))

    def test_gaps_are_filled_in_the_world_and_boxes_stand_on_their_bottoms(self):
        import track3d as T
        poses = [T.rigid(0.0, 0.0, 2.0 * k) for k in range(3)]
        frames = [[_box("car", 0.0, 10.0, score=0.9)], [],
                  [_box("car", 0.0, 6.0, score=0.5, z=0.0, size=(4.5, 1.9, 3.6))]]
        t = T.link(frames, poses)[0]
        out = T.track_boxes(t, poses)
        self.assertEqual([(b[0], b[6]) for b in out], [(0, False), (1, True), (2, False)])
        self.assertAlmostEqual(out[1][2], 8.0)            # world (0, 10) from 2 m on
        for b in out:
            self.assertEqual(b[4], (4.5, 1.9, 1.6))       # one size: the weighted median
            self.assertAlmostEqual(b[3], -1.0)            # bottom -1.8 + 1.6 / 2, frame 2 too


class TrackerSelection(unittest.TestCase):
    """track3d.left_out, in_range_runs and the sequences."""

    @staticmethod
    def _info(group, best=0.9, n=6, first=0, last=5, at=10.0, cls=None):
        boxes = [(k, 0.0, at, -1.0, (4.5, 1.9, 1.6), 0.0, False) for k in range(first, last + 1)]
        return {"group": group, "class": cls or {"vehicle": "car", "barrier": "barrier",
                                                 "pedestrian": "pedestrian",
                                                 "two_wheels": "bicycle"}[group],
                "max": best, "n": n, "first": first, "last": last, "boxes": boxes}

    def test_each_reason(self):
        import track3d as T
        self.assertEqual(T.left_out(self._info("two_wheels"), 10), "off")
        self.assertEqual(T.left_out(self._info("vehicle", best=0.49), 10), "score")
        self.assertEqual(T.left_out(self._info("vehicle", at=51.0), 10), "range")
        self.assertEqual(T.left_out(self._info("barrier", at=30.5), 10), "range")
        self.assertEqual(T.left_out(self._info("vehicle", n=2, first=3, last=4), 10), "short")
        self.assertIsNone(T.left_out(self._info("vehicle"), 10))

    def test_a_short_vehicle_on_a_sequence_edge_is_kept(self):
        import track3d as T
        self.assertIsNone(T.left_out(self._info("vehicle", n=2, first=0, last=1), 10))
        self.assertIsNone(T.left_out(self._info("vehicle", n=1, first=9, last=9), 10))
        self.assertEqual(T.left_out(self._info("vehicle", n=2, first=0, last=1), 10,
                                    min_boxes=2), None)

    def test_barriers_and_pedestrians_are_not_held_to_the_box_count(self):
        import track3d as T
        self.assertIsNone(T.left_out(self._info("barrier", n=1, first=4, last=4), 10))
        self.assertIsNone(T.left_out(self._info("pedestrian", n=1, first=4, last=4), 10))

    def test_floors_can_be_changed_and_a_group_switched_on(self):
        import track3d as T
        floors = dict(T.MIN_SCORE, two_wheels=0.5, vehicle=0.95)
        self.assertIsNone(T.left_out(self._info("two_wheels", best=0.6), 10, floors))
        self.assertEqual(T.left_out(self._info("vehicle", best=0.9), 10, floors), "score")

    def test_nearest_counts_only_detected_boxes(self):
        import track3d as T
        boxes = [(0, 0.0, 60.0, 0, (1, 1, 1), 0, True), (1, 0.0, 45.0, 0, (1, 1, 1), 0, False)]
        self.assertAlmostEqual(T.nearest(boxes), 45.0)

    def test_range_cuts_a_track_and_drops_a_stretch_without_a_detection(self):
        import track3d as T

        def boxes(ys, made=None):
            made = made or [False] * len(ys)
            return [(k, 0.0, y, 0, (1, 1, 1), 0, m) for k, (y, m) in enumerate(zip(ys, made))]
        runs = T.in_range_runs(boxes([29.0, 29.5, 31.0, 29.9, 29.7]), 30.0)
        self.assertEqual([[b[0] for b in r] for r in runs], [[0, 1], [3, 4]])
        runs = T.in_range_runs(boxes([29.0, 31.0, 29.5, 31.0], [False, False, True, False]), 30.0)
        self.assertEqual([[b[0] for b in r] for r in runs], [[0]])
        self.assertEqual(T.in_range_runs(boxes([31.0, 32.0]), 30.0), [])

    def test_sequences_from_names(self):
        import track3d as T
        self.assertEqual(T.scene_key("week3-cuboid3d/G07/pointcloud/G07-M1-A-000001.pcd"),
                         "G07-M1-A")
        self.assertEqual(T.scene_key("a\\b\\X-Y-000003.pcd"), "X-Y")
        self.assertEqual(T.scene_key("a/b/000001.pcd"), "a/b")
        self.assertEqual(T.scene_key("000001.pcd"), "")
        names = ["A-1.pcd", "A-2.pcd", "B-1.pcd", "B-2.pcd", "A-3.pcd"]
        cut = T.scenes([{"index": i, "name": n} for i, n in enumerate(names)])
        self.assertEqual([(k, [f["index"] for f in fs]) for k, fs in cut],
                         [("A", [0, 1]), ("B", [2, 3]), ("A", [4])])
        gap = T.scenes([{"index": i, "name": "A-%d.pcd" % i} for i in (0, 1, 3)])
        self.assertEqual([[f["index"] for f in fs] for _, fs in gap], [[0, 1], [3]])

    def test_the_defaults_are_the_measured_ones(self):
        # Changing one of these changes what was measured; re-measure before editing.
        # MIN_SCORE: the fine-tuned weights, chosen on nuScenes val (2026-11-30).
        # MIN_SCORE_PUBLISHED: the published weights, judged by eye on job 2801.
        import track3d as T
        self.assertEqual(T.MIN_SCORE, {"vehicle": 0.60, "barrier": 0.55, "pedestrian": 0.65,
                                       "two_wheels": None})
        self.assertEqual(T.MIN_SCORE_PUBLISHED, {"vehicle": 0.50, "barrier": 0.45, "pedestrian": 0.55,
                                                 "two_wheels": None})
        self.assertEqual(T.RANGE, {"vehicle": 50.0, "two_wheels": 40.0, "pedestrian": 40.0,
                                   "barrier": 30.0})
        self.assertEqual(T.MIN_BOXES, 3)
        self.assertEqual(set(T.LABELS.values()), set(an.LIDAR_LABELS))


class CloudFrames(unittest.TestCase):
    """fetch_clouds and local_clouds, without a server."""

    @staticmethod
    def _zip(files):
        import io
        import zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for name, data in files:
                zf.writestr(name, data)
        return buf.getvalue()

    @staticmethod
    def _server(meta, chunks, calls):
        def get(host, path, token, binary=False):
            calls.append(path)
            if path.endswith("/data/meta"):
                return meta
            return chunks[int(path.rsplit("index=", 1)[1])]
        return get

    META = {"frames": [{"name": "x/S-A-%06d.pcd" % i, "width": i + 1, "height": 1}
                       for i in range(3)],
            "chunk_size": 2, "start_frame": 10, "deleted_frames": [11]}

    def test_chunks_map_to_frames_and_each_loads_once(self):
        from unittest import mock
        chunks = {0: self._zip([("000001.pcd", b"B"), ("000000.pcd", b"A")]),
                  1: self._zip([("000002.pcd", b"C")])}
        calls = []
        with mock.patch.object(ck, "get", self._server(self.META, chunks, calls)):
            frames = ck.fetch_clouds("h", "t", 7)
            self.assertEqual([(f["index"], f["number"], f["points"]) for f in frames],
                             [(0, 10, 1), (1, 12, 3)])
            self.assertEqual([frames[0]["load"](), frames[0]["load"](), frames[1]["load"]()],
                             [b"A", b"A", b"C"])
        self.assertEqual([c for c in calls if "type=chunk" in c],
                         ["/api/jobs/7/data?type=chunk&quality=original&index=0",
                          "/api/jobs/7/data?type=chunk&quality=original&index=1"])

    def test_a_chunk_with_the_wrong_file_count_is_refused(self):
        from unittest import mock
        chunks = {0: self._zip([("000000.pcd", b"A")])}
        with mock.patch.object(ck, "get", self._server(self.META, chunks, [])):
            frames = ck.fetch_clouds("h", "t", 7)
            with self.assertRaises(ValueError) as e:
                frames[0]["load"]()
        self.assertIn("cannot be matched", str(e.exception))

    def test_the_cache_is_written_then_read(self):
        import os
        import tempfile
        from unittest import mock
        chunks = {0: self._zip([("000000.pcd", b"A"), ("000001.pcd", b"B")])}
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(ck, "get", self._server(self.META, chunks, [])):
                frames = ck.fetch_clouds("h", "t", 7, cache_dir=d)
                self.assertEqual(frames[0]["load"](), b"A")
            self.assertTrue(os.path.exists(os.path.join(d, "000010.pcd")))
            with mock.patch.object(ck, "get", self._server(self.META, {}, [])):
                again = ck.fetch_clouds("h", "t", 7, cache_dir=d)
                self.assertEqual(again[0]["load"](), b"A")    # no chunk asked for

    def test_local_clouds_come_in_name_order_and_bad_folders_are_refused(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for name, data in (("b.pcd", b"2"), ("a.PCD", b"1"), ("c.txt", b"x")):
                with open(os.path.join(d, name), "wb") as fh:
                    fh.write(data)
            frames = ck.local_clouds(d)
            self.assertEqual([(f["index"], f["name"]) for f in frames], [(0, "a.PCD"), (1, "b.pcd")])
            self.assertEqual(frames[1]["load"](), b"2")
            with self.assertRaises(ck.BadInput):
                ck.local_clouds(os.path.join(d, "nope"))
            empty = os.path.join(d, "empty")
            os.mkdir(empty)
            with self.assertRaises(ck.BadInput):
                ck.local_clouds(empty)

    def test_a_3d_cuboid_and_its_points_agree(self):
        want = [1.0, 2.0, 3.0, 0.0, 0.0, 0.5, 4.0, 2.0, 1.5] + [0.0] * 7
        self.assertEqual(ck.cuboid_3d_points((1, 2, 3), (0, 0, 0.5), (4, 2, 1.5)), want)
        self.assertEqual(ck.cuboid_3d(5, 2, (1, 2, 3), (0, 0, 0.5), (4, 2, 1.5))["points"], want)
        with self.assertRaises(ValueError):
            ck.cuboid_3d_points((1, 2), (0, 0, 0), (1, 1, 1))


class DimensionGuard3D(unittest.TestCase):
    """The 3D task runs where the job is known to be 3D, and nowhere else."""

    def test_the_3d_task_runs_on_a_3d_job_only(self):
        self.assertIsNone(ck.dimension_verdict("3d", "lidar3d", "cuboid", "3d"))
        why = ck.dimension_verdict("2d", "lidar3d", "cuboid", "3d")
        self.assertIn("lidar3d", why)
        self.assertIn("2d job", why)
        self.assertIn("could not confirm", ck.dimension_verdict(None, "lidar3d", "cuboid", "3d"))

    def test_2d_tasks_are_unchanged_by_the_new_argument(self):
        self.assertIsNone(ck.dimension_verdict("2d", "t", "polygon", "2d"))
        self.assertIsNone(ck.dimension_verdict(None, "t", "polygon"))
        self.assertIsNotNone(ck.dimension_verdict("3d", "t", "polygon"))

    def test_the_registry_and_the_point_cloud_list_agree(self):
        reg = an.load_registry()
        for name, spec in reg.items():
            self.assertEqual(spec.get("dimension") == "3d", name in an.POINT_CLOUD_TASKS, name)
        self.assertEqual(reg["lidar3d"].get("kind"), "tracks")

    def test_the_guide_does_not_offer_the_3d_task(self):
        import guide
        ok, why = guide.fit("lidar3d", an.load_registry()["lidar3d"],
                            [{"name": "Car", "type": "cuboid"}], None)
        self.assertFalse(ok)
        self.assertIn("command line", why)


class LidarAdapter(unittest.TestCase):
    """adapter_lidar3d end to end with the detector, the ego motion and the
    files replaced by planted ones, so each rule can be seen to fire."""

    LABELS = {"Car": 1, "Barrier": 2, "Pedestrian": 3, "Truck": 4}

    def _run(self, plant, n=6, total=10, label_map=None, points=None, blob=None, judge=None,
             **flags):
        """plant: {frame position: detector boxes}; judge: the same for the
        second model, which runs only when it is given."""
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest import mock
        import lidar3d
        import pointpillars
        import track3d
        data = blob if blob is not None else _pcd([(0, 0, 0, 0)])
        frames = [{"index": i, "number": i, "name": "S-A-%06d.pcd" % (i + 1),
                   "points": points, "load": (lambda: data)} for i in range(n)]
        a = SimpleNamespace(model="m.pth", total_frames=total, wanted=None,
                            lidar_min_score=None, lidar_min_boxes=3, lidar_judge=judge is not None)
        for k, v in flags.items():
            setattr(a, k, v)

        def planted(source):
            seen = {"k": 0}

            def detect(model, cloud, device="cpu", score_floor=0.1):
                k = seen["k"]
                seen["k"] += 1
                return [dict(b) for b in source.get(k, [])]
            return detect
        err = io.StringIO()
        with mock.patch.object(lidar3d, "load_model", lambda path, dev="cpu": object()), \
                mock.patch.object(lidar3d, "detect", planted(plant)), \
                mock.patch.object(pointpillars, "load_model", lambda path, dev="cpu": object()), \
                mock.patch.object(pointpillars, "detect", planted(judge or {})), \
                mock.patch.object(track3d, "sequence_poses",
                                  lambda clouds: ([np.eye(3)] * len(clouds),
                                                  [(1.0, 0.0)] * len(clouds))), \
                contextlib.redirect_stderr(err):
            tracks, totals = an.adapter_lidar3d(frames, label_map or self.LABELS, a)
        return tracks, totals, err.getvalue()

    def test_the_second_model_drops_what_it_does_not_see(self):
        plant = {k: [_box("car", 0.0, 10.0), _box("truck", 25.0, 25.0, score=0.9),
                     _box("pedestrian", 5.0, -5.0, score=0.9, size=(0.7, 0.7, 1.7))]
                 for k in range(6)}
        judge = {2: [_box("car", 0.3, 10.2, score=0.8),            # the car, once
                     _box("car", 25.0, 25.0, score=0.25),          # under 0.3 for vehicles
                     _box("barrier", 25.0, 25.0, score=0.9)]}      # wrong group: no help
        _, totals, err = self._run(plant, judge=judge)
        self.assertEqual(totals, {"Car": 1, "Pedestrian": 1})      # pedestrians are not asked
        self.assertIn("1 not seen by the second model", err)
        _, totals, _ = self._run(plant)                            # --no-lidar-judge
        self.assertEqual(totals, {"Car": 1, "Truck": 1, "Pedestrian": 1})

    @staticmethod
    def _plant():
        """Six frames: one of each case."""
        barrier_y = [29.6, 29.8, 30.2, 29.9, 29.7, 29.5]
        plant = {}
        for k in range(6):
            car = _box("car", 0.0, 10.0)
            if k == 2:
                car = _box("car", 0.0, 10.0, z=0.0, size=(4.5, 1.9, 3.6))   # bottom still -1.8
            plant[k] = [car,
                        _box("truck", 25.0, 25.0, score=0.9, size=(8.0, 2.5, 3.0)),
                        _box("pedestrian", 45.0, 0.0, score=0.9, size=(0.7, 0.7, 1.7)),
                        _box("bicycle", 5.0, 5.0, score=0.9, size=(1.8, 0.6, 1.2)),
                        _box("car", 0.0, -20.0, score=0.4),
                        _box("barrier", 0.5, barrier_y[k], score=0.7, size=(0.2, 2.4, 1.0))]
            if k in (2, 3):
                plant[k].append(_box("car", -15.0, 10.0, score=0.9))
        return plant

    def test_the_planted_scene(self):
        tracks, totals, err = self._run(self._plant())
        self.assertEqual(totals, {"Car": 1, "Truck": 1, "Barrier": 2})
        by = {}
        for t in tracks:
            by.setdefault(t["label_id"], []).append(t)
        car = by[1][0]["shapes"]
        self.assertEqual([(s["frame"], s["outside"]) for s in car],
                         [(k, False) for k in range(6)] + [(6, True)])   # job of 10 frames
        for s in car[:6]:
            p = s["points"]
            self.assertEqual(p[6:9], [4.5, 1.9, 1.6])
            self.assertAlmostEqual(p[2], -1.0)                 # standing on its bottom
            self.assertEqual((p[3], p[4], p[5]), (0.0, 0.0, 0.0))
        fences = sorted(([s["frame"] for s in t["shapes"]] for t in by[2]))
        self.assertEqual(fences, [[0, 1, 2], [3, 4, 5, 6]])    # cut at frame 2's 30.2 m
        p = by[2][0]["shapes"][0]["points"]
        self.assertEqual(p[6:9], [2.4, 0.2, 1.0])
        self.assertAlmostEqual(p[5], math.pi / 2)
        self.assertIn("kept 3 of 7 linked track(s), written as 4 CVAT track(s)", err)
        for words in ("1 Two_wheels", "1 never within range", "1 best box under",
                      "1 vehicle with too few boxes", "1 track(s) were cut",
                      "1 cuboid(s) of kept tracks lie past"):
            self.assertIn(words, err)
        ck.validate_tracks(tracks, 10)

    def test_a_track_reaching_the_job_s_last_frame_gets_no_outside_shape(self):
        tracks, _, _ = self._run({k: [_box("car", 0, 10)] for k in range(6)}, total=6)
        self.assertEqual([s["outside"] for s in tracks[0]["shapes"]], [False] * 6)

    def test_classes_limits_what_is_written_and_a_missing_label_is_named(self):
        _, totals, err = self._run(self._plant(), wanted={"Barrier"})
        self.assertEqual(totals, {"Barrier": 2})
        self.assertIn("2 not in --classes", err)
        _, totals, err = self._run(self._plant(), label_map={"Car": 1, "Barrier": 2})
        self.assertNotIn("Truck", totals)
        self.assertIn("no label for Truck", err)

    def test_files_out_of_step_with_cvat_or_unreadable_stop_the_run(self):
        with self.assertRaises(SystemExit) as e:
            self._run({}, points=5)                        # the file holds 1 point
        self.assertIn("out of step", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            self._run({}, blob=b"not a point cloud")
        self.assertIn("not a point cloud", str(e.exception))

    def test_flags_that_do_not_apply_are_refused(self):
        reg = an.load_registry()
        base = ["--task", "lidar3d", "--images", "x", "--dry-run"]
        p = an.build_parser(reg)
        self.assertEqual(an.run_problems(p.parse_args(base)), [])
        for extra in (["--preview", "d"], ["--show"], ["--clear"], ["--report", "r.md"],
                      ["--frames", "1,2"], ["--skip-annotated"]):
            problems = an.run_problems(p.parse_args(base + extra))
            self.assertEqual(len(problems), 1, extra)
            self.assertTrue(problems[0].startswith("lidar3d: " + extra[0]), problems)
        self.assertEqual(an.run_problems(p.parse_args(
            ["--task", "bbox", "--images", "x", "--dry-run", "--show"])), [])

    def test_min_score_flag(self):
        import argparse
        import contextlib
        import io
        got = an.lidar_min_score("vehicle=0.6, two_wheels=0.5,barrier=off")
        self.assertEqual(got, {"vehicle": 0.6, "two_wheels": 0.5, "barrier": None,
                               "pedestrian": 0.65})
        self.assertEqual(an.lidar_min_score(""), dict(__import__("track3d").MIN_SCORE))
        for bad in ("cars=0.5", "vehicle", "vehicle=x", "vehicle=1.5"):
            with self.assertRaises(ValueError):
                an.lidar_min_score(bad)
        with self.assertRaises(argparse.ArgumentTypeError):
            an._min_score_arg("vehicle=2")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            an.build_parser(an.load_registry()).parse_args(
                ["--task", "lidar3d", "--lidar-min-score", "trucks=0.5"])

    def test_job_label_matching(self):
        self.assertEqual(an.job_label("Car", {"Car": 1}), 1)
        self.assertEqual(an.job_label("Car", {"car": 2}), 2)
        self.assertEqual(an.job_label("Construction_vehicle", {"Construction vehicle": 3}), 3)
        self.assertIsNone(an.job_label("Bus", {"Car": 1}))


class SecondModel(unittest.TestCase):
    """pointpillars.py's anchors, decoding and NMS, and track3d's use of it."""

    def test_anchors_come_in_the_head_s_order(self):
        import pointpillars as PP
        a = PP.anchors(2, 1)                          # a 2 x 2 map over +-50 m: centres -25, 25
        self.assertEqual(a.shape, (2 * 2 * 8, 9))
        np.testing.assert_allclose(a[0][:7], [-25, -25, -1.8, 2.5981, 0.866, 1.0, 0.0], atol=1e-5)
        self.assertAlmostEqual(float(a[1][6]), 1.57, places=5)      # then the other rotation
        np.testing.assert_allclose(a[2][3:6], [1.7321, 0.5774, 1.0], atol=1e-5)  # then the next size
        self.assertEqual((float(a[8][0]), float(a[8][1])), (25.0, -25.0))      # x moves before y
        np.testing.assert_allclose(PP.anchors(2, 4)[0][3:6], [4 * 2.5981, 4 * 0.866, 4.0], atol=1e-4)

    def test_decode_turns_deltas_into_a_box_on_its_bottom(self):
        import pointpillars as PP
        anc = np.array([[0, 0, -1.8, 2.0, 1.0, 1.0, 0.3, 0, 0]], np.float32)
        np.testing.assert_allclose(PP.decode(anc, np.zeros((1, 9), np.float32))[0][:7],
                                   [0, 0, -1.8, 2.0, 1.0, 1.0, 0.3], atol=1e-6)
        d = np.array([[1, 0, 0, math.log(2), 0, math.log(2), 0.1, 0.5, 0]], np.float32)
        got = PP.decode(anc, d)[0]
        self.assertAlmostEqual(float(got[0]), math.sqrt(5), places=5)   # one diagonal along x
        self.assertAlmostEqual(float(got[3]), 4.0, places=5)
        self.assertAlmostEqual(float(got[2]), -1.8 + 0.5 - 1.0, places=5)  # centre kept, taller box
        self.assertAlmostEqual(float(got[6]), 0.4, places=5)
        self.assertAlmostEqual(float(got[7]), 0.5, places=5)

    def test_rotated_nms_drops_an_overlap_and_keeps_a_neighbour(self):
        import pointpillars as PP
        boxes = np.array([[0, 0, 4, 2, 0], [0.3, 0, 4, 2, 0.1], [0, 3, 4, 2, 0]], float)
        self.assertEqual(PP.rotated_nms(boxes, np.array([0.9, 0.8, 0.7])), [0, 2])
        self.assertEqual(PP.rotated_nms(boxes, np.array([0.9, 0.8, 0.7]), thr=0.95), [0, 1, 2])
        self.assertEqual(PP.rotated_nms(np.zeros((0, 5)), np.zeros(0)), [])

    def test_weights_not_the_published_file_are_refused(self):
        import os
        import tempfile
        import pointpillars as PP
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.pth")
            with open(p, "wb") as fh:
                fh.write(b"x")
            with self.assertRaises(SystemExit) as e:
                PP.load_model(p)
            self.assertIn("not the published checkpoint", str(e.exception))
            with self.assertRaises(SystemExit) as e:
                PP.load_model(os.path.join(d, "missing.pth"))
            self.assertIn("24.7 MB", str(e.exception))

    def test_second_opinion_takes_the_best_nearby_box_of_the_group(self):
        import track3d as T
        rows = [(0, 0.0, 10.0, -1, (4.5, 1.9, 1.6), 0.0, False),
                (1, 0.0, 10.0, -1, (4.5, 1.9, 1.6), 0.0, True)]          # gap-filled: not asked
        judge = [[_box("car", 1.5, 10.0, score=0.4), _box("truck", 0, 10, score=0.6),
                  _box("barrier", 0, 10, score=0.9), _box("car", 2.5, 10.0, score=0.95)],
                 [_box("car", 0, 10, score=0.99)]]
        self.assertAlmostEqual(T.second_opinion(rows, judge, "vehicle"), 0.6)
        self.assertEqual(T.second_opinion(rows, judge, "pedestrian"), 0.0)
        self.assertAlmostEqual(T.second_opinion(rows, judge, "vehicle", radius=3.0), 0.95)

    def test_the_confirm_floors_are_the_measured_ones(self):
        import track3d as T
        self.assertEqual(T.CONFIRM, {"vehicle": 0.3, "barrier": 0.2, "pedestrian": None,
                                     "two_wheels": None})
        self.assertEqual(T.CONFIRM_RADIUS, 2.0)

    def test_the_real_second_model_finds_the_car_behind(self):
        # Measured 2026-11-25 on the fixture's first sweep: car 0.95, 0.05 m
        # from CenterPoint's box at (-0.12, -8.57). Skipped without the files.
        import os
        import lidar3d
        import pointpillars as PP
        here = os.path.dirname(os.path.abspath(an.__file__))
        w = os.path.join(here, "models", PP.WEIGHTS)
        f = os.path.join(here, "fixtures", "lidar2801", "G07-M1-A-000001.pcd")
        if not (os.path.exists(w) and os.path.exists(f)):
            self.skipTest("no PointPillars checkpoint or no lidar2801 fixture here")
        with open(f, "rb") as fh:
            cloud = lidar3d.read_pcd(fh.read())
        boxes = PP.detect(PP.load_model(w, "cpu"), cloud, "cpu")
        best = min(boxes, key=lambda b: math.hypot(b["centre"][0] + 0.12, b["centre"][1] + 8.57))
        self.assertEqual(best["label"], "car")
        self.assertLess(math.hypot(best["centre"][0] + 0.12, best["centre"][1] + 8.57), 0.15)
        self.assertGreater(best["score"], 0.85)
        self.assertAlmostEqual(best["size"][0], 4.4, delta=0.3)


class CameraReview(unittest.TestCase):
    """camreview.py and --lidar-review, with a stand-in for Claude: no API call."""

    @staticmethod
    def _jpeg(w=1600, h=900):
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (w, h), (90, 90, 90)).save(buf, "JPEG")
        return buf.getvalue()

    def test_the_decision_rule(self):
        import camreview as C
        self.assertEqual(C.decide("not_real", "none", "Car"), ("drop", None))
        self.assertEqual(C.decide("real", "Truck", "Car"), ("relabel", "Truck"))
        self.assertEqual(C.decide("real", "Car", "Car"), ("keep", None))
        for verdict in ("unclear", "refused", "unreviewed"):
            self.assertEqual(C.decide(verdict, "Truck", "Car"), ("keep", None))
        self.assertEqual(C.decide("real", "none", "Car"), ("keep", None))

    def test_cost_at_the_model_s_price(self):
        import camreview as C
        self.assertAlmostEqual(C.cost(125268, 13844), 0.78, places=2)   # the measured run
        self.assertEqual(C.MODEL, "claude-opus-5-5")

    def test_cameras_and_projection(self):
        import camreview as C
        self.assertEqual(C.best_cam(0, 20), "CAM_FRONT")
        self.assertEqual(C.best_cam(0, -20), "CAM_BACK")
        self.assertEqual(C.best_cam(20, 15), "CAM_FRONT_RIGHT")
        self.assertEqual(C.best_cam(-20, -8), "CAM_BACK_LEFT")
        uv, depth = C.project("CAM_FRONT", [(0.0, 20.0, -0.3), (2.0, 20.0, -0.3)])
        self.assertAlmostEqual(uv[0][0], 816.0)          # straight ahead: the centre column
        self.assertAlmostEqual(uv[0][1], 491.0)          # at the camera's height: the centre row
        self.assertGreater(uv[1][0], uv[0][0])           # to the right lands to the right
        self.assertAlmostEqual(depth[0], 20.0)

    def test_a_crop_is_a_small_jpeg_round_the_box(self):
        import camreview as C
        from PIL import Image
        out = C.crop(self._jpeg(), "CAM_FRONT", (0.0, 20.0, -1.0, (4.5, 1.9, 1.6), 1.57))
        im = Image.open(io.BytesIO(out))
        self.assertLessEqual(max(im.size), 800)
        self.assertLess(im.width, 1600)                   # cropped, not the whole picture
        behind = C.crop(self._jpeg(), "CAM_FRONT", (0.0, -20.0, -1.0, (4.5, 1.9, 1.6), 0.0))
        self.assertEqual(Image.open(io.BytesIO(behind)).size, (800, 450))   # nothing to draw

    def _run(self, verdicts, pictures=True):
        """The adapter on a planted car and barrier, Claude replaced by verdicts:
        {label: (verdict, label)}."""
        import contextlib
        from types import SimpleNamespace
        from unittest import mock
        import camreview
        import lidar3d
        import track3d
        jpeg = self._jpeg()
        plant = {k: [_box("car", 0.0, 10.0), _box("barrier", 12.0, 8.0, score=0.7,
                                                   size=(0.2, 2.4, 1.0))] for k in range(6)}
        frames = [{"index": i, "number": i, "name": "S-A-%06d.pcd" % (i + 1), "points": None,
                   "load": (lambda: _pcd([(0, 0, 0, 0)])),
                   "pictures": ((lambda: {c: jpeg for c in camreview.CAMS}) if pictures else None)}
                  for i in range(6)]
        asked = []

        class Fake(object):
            calls = tokens_in = tokens_out = 0

            def __init__(self):
                pass

            def ask(self, crop, label, cam, dist):
                asked.append((label, cam))
                Fake.calls += 1
                v, lab = verdicts.get(label, ("real", label))
                return {"verdict": v, "label": lab, "reason": "stand-in"}
        seen = {"k": 0}

        def detect(model, cloud, device="cpu", score_floor=0.1):
            seen["k"] += 1
            return [dict(b) for b in plant[seen["k"] - 1]]
        a = SimpleNamespace(model="m.pth", total_frames=6, wanted=None, lidar_min_score=None,
                            lidar_min_boxes=3, lidar_judge=False, lidar_review=True)
        err = io.StringIO()
        with mock.patch.object(lidar3d, "load_model", lambda p, d="cpu": object()), \
                mock.patch.object(lidar3d, "detect", detect), \
                mock.patch.object(camreview, "Reviewer", Fake), \
                mock.patch.object(track3d, "sequence_poses",
                                  lambda c: ([np.eye(3)] * len(c), [(1.0, 0.0)] * len(c))), \
                contextlib.redirect_stderr(err):
            tracks, totals = an.adapter_lidar3d(frames, {"Car": 1, "Truck": 2, "Barrier": 3}, a)
        return tracks, totals, err.getvalue(), asked

    def test_a_track_called_not_real_is_not_written(self):
        tracks, totals, err, asked = self._run({"Barrier": ("not_real", "none")})
        self.assertEqual(totals, {"Car": 1})
        self.assertIn("1 not real by the camera review", err)
        self.assertEqual(sorted(asked), [("Barrier", "CAM_FRONT_RIGHT"), ("Car", "CAM_FRONT")])

    def test_a_track_called_another_class_takes_it(self):
        tracks, totals, err, _ = self._run({"Car": ("real", "Truck")})
        self.assertEqual(totals, {"Truck": 1, "Barrier": 1})
        self.assertEqual(sorted(t["label_id"] for t in tracks), [2, 3])
        self.assertIn("1 relabelled (Car->Truck)", err)

    def test_unclear_keeps_and_no_pictures_means_no_question(self):
        _, totals, _, _ = self._run({"Car": ("unclear", "none")})
        self.assertEqual(totals, {"Car": 1, "Barrier": 1})
        _, totals, err, asked = self._run({"Car": ("not_real", "none")}, pictures=False)
        self.assertEqual((totals, asked), ({"Car": 1, "Barrier": 1}, []))
        self.assertIn("2 unreviewed", err)

    def test_fetch_clouds_hands_out_each_frame_s_pictures(self):
        import zipfile
        from unittest import mock
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("x/CAM_FRONT.jpg", b"F")
            zf.writestr("x/CAM_BACK.jpg", b"B")
        meta = {"frames": [{"name": "S-A-000001.pcd", "width": 1, "height": 1,
                            "has_related_context": True},
                           {"name": "S-A-000002.pcd", "width": 1, "height": 1}],
                "chunk_size": 2, "start_frame": 0}
        calls = []

        def get(host, path, token, binary=False):
            calls.append(path)
            return meta if path.endswith("/data/meta") else buf.getvalue()
        with mock.patch.object(ck, "get", get):
            frames = ck.fetch_clouds("h", "t", 9)
            self.assertEqual(frames[0]["pictures"](), {"CAM_FRONT": b"F", "CAM_BACK": b"B"})
            self.assertIsNone(frames[1]["pictures"])
        self.assertIn("/api/jobs/9/data?type=context_image&quality=original&number=0", calls)

    def test_the_flag_is_off_unless_asked(self):
        p = an.build_parser(an.load_registry())
        self.assertFalse(p.parse_args(["--task", "lidar3d"]).lidar_review)
        self.assertTrue(p.parse_args(["--task", "lidar3d", "--lidar-review"]).lidar_review)

    def test_without_the_add_on_the_flag_says_how_to_install_it(self):
        import os
        import sys
        from unittest import mock
        import camreview
        with mock.patch.dict(sys.modules, {"anthropic": None}), \
                self.assertRaises(SystemExit) as e:
            camreview.Reviewer()
        self.assertIn("pip install -r requirements-review.txt", str(e.exception))
        self.assertNotIn("anthropic", open(os.path.join(os.path.dirname(an.__file__),
                                                        "requirements.txt")).read().lower())

    def test_no_key_ships_with_the_tool(self):
        import os
        import glob
        import re
        here = os.path.dirname(os.path.abspath(an.__file__))
        for path in glob.glob(os.path.join(here, "*.py")) + glob.glob(os.path.join(here, "*.md")) \
                + glob.glob(os.path.join(here, "*.txt")) + glob.glob(os.path.join(here, "*.json")):
            with open(path, encoding="utf-8", errors="replace") as fh:
                self.assertIsNone(re.search(r"sk-ant-[A-Za-z0-9_-]{8,}", fh.read()), path)


class LidarMain(unittest.TestCase):
    """main() with the 3D task: the frames it reads, the labels offline, and
    the frame count its tracks are checked against."""

    def _fake(self, seen, against_whole=True):
        def adapter(frames, label_map, a):
            seen.update(n=len(frames), total=a.total_frames, labels=sorted(label_map))
            shapes = [ck.tracked_shape(f["index"], "cuboid", [0.0] * 16) for f in frames]
            end = a.total_frames if against_whole else len(frames)
            return [ck.track(label_map.get("Car", 1), ck.close_track(shapes, end))], {}
        return adapter

    def _folder(self, d, n=6):
        import os
        for i in range(n):
            with open(os.path.join(d, "S-A-%06d.pcd" % (i + 1)), "wb") as fh:
                fh.write(_pcd([(0, 0, 0, 0)]))

    def test_offline_it_reads_clouds_and_checks_tracks_against_the_whole_folder(self):
        import contextlib
        import io
        import tempfile
        from unittest import mock
        for whole, verdict in ((True, "1 track(s) pass validation"),
                               (False, "VALIDATION WOULD FAIL")):
            seen, err = {}, io.StringIO()
            with tempfile.TemporaryDirectory() as d:
                self._folder(d)
                with mock.patch.dict(an.ADAPTERS, {"lidar3d": self._fake(seen, whole)}), \
                        contextlib.redirect_stderr(err):
                    an.main(["--task", "lidar3d", "--images", d, "--dry-run", "--limit", "3"])
            self.assertEqual((seen["n"], seen["total"]), (3, 6))
            self.assertEqual(seen["labels"], sorted(an.LIDAR_LABELS))
            self.assertIn(verdict, err.getvalue())

    def test_a_push_into_a_job_that_holds_work_stops(self):
        import contextlib
        from types import SimpleNamespace
        held = {"tracks": [{}] * 646, "shapes": [], "tags": []}
        for push, dry, allow, refused in ((True, False, False, True), (True, True, False, False),
                                          (True, False, True, False), (False, False, False, False)):
            a = SimpleNamespace(job=2620, push=push, dry_run=dry, allow_nonempty_job=allow)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                why = an.nonempty_refusal(a, held)
            self.assertEqual(why is not None, refused, (push, dry, allow))
            self.assertIn("job 2620 already holds 646 track(s), 0 shape(s), 0 tag(s)", err.getvalue())
            if refused:
                self.assertIn("--allow-nonempty-job", why)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(an.nonempty_refusal(
                SimpleNamespace(job=1, push=True, dry_run=False, allow_nonempty_job=False),
                {"tracks": [], "shapes": [], "tags": []}))
            self.assertIsNotNone(an.nonempty_refusal(
                SimpleNamespace(job=1, push=True, dry_run=False, allow_nonempty_job=False),
                {"tracks": [], "shapes": [{}], "tags": []}))

    def test_main_stops_before_the_model_when_the_job_is_not_empty(self):
        import contextlib
        from unittest import mock

        def never(*a, **k):
            raise AssertionError("frames were fetched for a push that should have stopped")
        with mock.patch.object(an.ck, "token_for", lambda h, u: "t"), \
                mock.patch.object(an.ck, "job_dimension", lambda h, t, j: "3d"), \
                mock.patch.object(an.ck, "get",
                                  lambda h, p, t, binary=False: {"tracks": [{}], "shapes": [], "tags": []}), \
                mock.patch.object(an.ck, "fetch_clouds", never), \
                contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as e:
            an.main(["--task", "lidar3d", "--job", "5", "--push"])
        self.assertIn("refusing to push into job 5", str(e.exception))

    def test_a_2d_job_refuses_the_3d_task(self):
        import contextlib
        import io
        from unittest import mock
        with mock.patch.object(an.ck, "token_for", lambda h, u: "t"), \
                mock.patch.object(an.ck, "job_dimension", lambda h, t, j: "2d"), \
                contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as e:
            an.main(["--task", "lidar3d", "--job", "5", "--dry-run"])
        self.assertIn("refusing to write to job 5", str(e.exception))
        self.assertIn("2d job", str(e.exception))

    def test_a_3d_job_reads_clouds_not_images(self):
        import contextlib
        import io
        from unittest import mock
        frames = [{"index": i, "number": i, "name": "S-A-%06d.pcd" % (i + 1), "points": 1,
                   "load": (lambda: _pcd([(0, 0, 0, 0)]))} for i in range(4)]
        seen, err = {}, io.StringIO()

        def no_images(*a, **k):
            raise AssertionError("fetch_frames was called for a point-cloud job")
        with mock.patch.object(an.ck, "token_for", lambda h, u: "t"), \
                mock.patch.object(an.ck, "job_dimension", lambda h, t, j: "3d"), \
                mock.patch.object(an.ck, "fetch_clouds", lambda h, t, j, c=None: frames), \
                mock.patch.object(an.ck, "fetch_frames", no_images), \
                mock.patch.object(an.ck, "label_ids", lambda h, t, j: {"Car": 9}), \
                mock.patch.object(an.ck, "get", lambda h, p, t, binary=False: {"tracks": [], "shapes": [], "tags": []}), \
                mock.patch.dict(an.ADAPTERS, {"lidar3d": self._fake(seen)}), \
                contextlib.redirect_stderr(err):
            an.main(["--task", "lidar3d", "--job", "5", "--dry-run"])
        self.assertEqual((seen["n"], seen["total"]), (4, 4))
        self.assertIn("1 track(s) pass validation", err.getvalue())

    def test_a_push_goes_out_as_source_auto_unless_told_otherwise(self):
        """lidar3d is the N1-01A pre-label, so its tracks are recorded as the
        model's draft; --source manual still wins. The 2D tracking task stays
        manual (test_main_pushes_tracks_to_the_right_frames)."""
        import contextlib
        import io
        from unittest import mock
        frames = [{"index": i, "number": i, "name": "S-A-%06d.pcd" % (i + 1), "points": 1,
                   "load": (lambda: _pcd([(0, 0, 0, 0)]))} for i in range(4)]
        for extra, want in (([], "auto"), (["--source", "manual"], "manual")):
            posted, seen, err = [], {}, io.StringIO()
            with mock.patch.object(an.ck, "token_for", lambda h, u: "t"), \
                    mock.patch.object(an.ck, "job_dimension", lambda h, t, j: "3d"), \
                    mock.patch.object(an.ck, "fetch_clouds", lambda h, t, j, c=None: frames), \
                    mock.patch.object(an.ck, "label_ids", lambda h, t, j: {"Car": 9}), \
                    mock.patch.object(an.ck, "get", lambda h, p, t, binary=False: {"tracks": [], "shapes": [], "tags": []}), \
                    mock.patch.object(an.ck, "patch", lambda h, p, t, payload: posted.append(payload)), \
                    mock.patch.object(an.ck, "verify_tracks", lambda h, t, j: "ok"), \
                    mock.patch.dict(an.ADAPTERS, {"lidar3d": self._fake(seen)}), \
                    contextlib.redirect_stderr(err):
                an.main(["--task", "lidar3d", "--job", "5", "--push"] + extra)
            self.assertEqual(len(posted), 1, extra)
            track = posted[0]["tracks"][0]
            self.assertEqual(track["source"], want, extra)
            self.assertEqual({s["source"] for s in track["shapes"] if "source" in s} | {want},
                             {want}, extra)


class LidarBevfusion(unittest.TestCase):
    """lidar3d --lidar-bevfusion, off by default: the flag, what it refuses, the
    imports it keeps out of every other run, the weights check, and the steps
    of pipeline3d.py one by one."""

    LABELS = {"Car": 1, "Barrier": 2, "Pedestrian": 3, "Truck": 4, "Two_wheels": 5}

    @staticmethod
    def _args(argv):
        return an.build_parser(an.load_registry()).parse_args(argv)

    @staticmethod
    def _folder(d, n=6):
        import os
        for i in range(n):
            with open(os.path.join(d, "S-A-%06d.pcd" % (i + 1)), "wb") as fh:
                fh.write(_pcd([(0, 0, 0, 0)]))

    # ---------------------------------------------------------------- the flag

    def test_the_flag_is_off_by_default(self):
        a = self._args(["--task", "lidar3d", "--images", "x", "--dry-run"])
        self.assertIs(a.lidar_bevfusion, False)
        self.assertEqual(an.bevfusion_problems(a), [])
        a = self._args(["--task", "lidar3d", "--images", "x", "--dry-run", "--lidar-bevfusion"])
        self.assertIs(a.lidar_bevfusion, True)
        self.assertEqual(an.run_problems(a), [])

    def test_flags_that_would_change_one_part_of_it_are_refused(self):
        a = self._args(["--task", "lidar3d", "--images", "x", "--dry-run", "--lidar-bevfusion",
                        "--no-lidar-judge", "--lidar-min-score", "vehicle=0.5"])
        problems = an.run_problems(a)
        self.assertEqual(len(problems), 2, problems)
        self.assertIn("--no-lidar-judge", problems[0])
        self.assertIn("--lidar-min-score", problems[1])
        # Without the flag the same two flags are what they always were.
        a = self._args(["--task", "lidar3d", "--images", "x", "--dry-run",
                        "--no-lidar-judge", "--lidar-min-score", "vehicle=0.5"])
        self.assertEqual(an.run_problems(a), [])

    def test_missing_weights_stop_before_any_login(self):
        import os
        import tempfile
        import bevfusion3d
        with tempfile.TemporaryDirectory() as d:
            missing = os.path.join(d, bevfusion3d.WEIGHTS)
            with self.assertRaises(SystemExit) as cm:
                bevfusion3d.require_weights(missing)
            self.assertIn("no weights at", str(cm.exception))
            with open(missing, "wb") as fh:
                fh.write(b"x")
            self.assertIsNone(bevfusion3d.require_weights(missing))

    def test_the_flag_reaches_the_adapter(self):
        import contextlib
        import io
        import tempfile
        from unittest import mock
        import bevfusion3d
        for extra, want in (([], False), (["--lidar-bevfusion"], True)):
            seen = {}

            def adapter(frames, label_map, a):
                seen["flag"] = a.lidar_bevfusion
                seen["judge"] = a.lidar_judge
                shapes = [ck.tracked_shape(f["index"], "cuboid", [0.0] * 16) for f in frames]
                return [ck.track(label_map["Car"], ck.close_track(shapes, a.total_frames))], {}
            err = io.StringIO()
            with tempfile.TemporaryDirectory() as d:
                self._folder(d)
                with mock.patch.dict(an.ADAPTERS, {"lidar3d": adapter}), \
                        mock.patch.object(bevfusion3d, "require_spconv", lambda: None), \
                        mock.patch.object(bevfusion3d, "require_cuda", lambda device=None: None), \
                        mock.patch.object(bevfusion3d, "require_weights", lambda path: None), \
                        contextlib.redirect_stderr(err):
                    an.main(["--task", "lidar3d", "--images", d, "--dry-run"] + extra)
            self.assertEqual(seen, {"flag": want, "judge": True}, extra)
            # The run's header names the weights that run, not --model's.
            self.assertEqual(bevfusion3d.WEIGHTS in err.getvalue(), want, extra)
            if want:
                self.assertIn("models/" + bevfusion3d.WEIGHTS, err.getvalue())

    def test_min_boxes_is_refused_with_the_flag(self):
        import track3d
        a = self._args(["--task", "lidar3d", "--images", "x", "--dry-run", "--lidar-bevfusion",
                        "--lidar-min-boxes", "2"])
        problems = an.run_problems(a)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("--lidar-min-boxes", problems[0])
        # The default value, written out, is not a change.
        a = self._args(["--task", "lidar3d", "--images", "x", "--dry-run", "--lidar-bevfusion",
                        "--lidar-min-boxes", str(track3d.MIN_BOXES)])
        self.assertEqual(an.run_problems(a), [])
        a = self._args(["--task", "lidar3d", "--images", "x", "--dry-run",
                        "--lidar-min-boxes", "2"])
        self.assertEqual(an.run_problems(a), [])

    def test_without_cuda_the_run_stops_in_one_line_before_any_frame(self):
        import contextlib
        import io
        import tempfile
        from unittest import mock
        import bevfusion3d
        import torch

        def never(frames, label_map, a):
            raise AssertionError("the adapter ran without a CUDA GPU")
        with tempfile.TemporaryDirectory() as d:
            self._folder(d)
            with mock.patch.object(bevfusion3d, "require_spconv", lambda: None), \
                    mock.patch.object(torch.cuda, "is_available", lambda: False), \
                    mock.patch.dict(an.ADAPTERS, {"lidar3d": never}), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as e:
                an.main(["--task", "lidar3d", "--images", d, "--dry-run", "--lidar-bevfusion"])
        text = str(e.exception)
        self.assertNotIn(chr(10), text)
        self.assertIn("needs a CUDA GPU", text)
        self.assertIn("Nothing was written", text)

    def test_load_model_on_a_cpu_device_stops_before_the_file_is_read(self):
        import os
        import tempfile
        from unittest import mock
        import bevfusion3d
        import torch

        def never(*args, **kwargs):
            raise AssertionError("the weights were read for a CPU device")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, bevfusion3d.WEIGHTS)
            with open(path, "wb") as fh:
                fh.write(b"x")
            with mock.patch.object(bevfusion3d, "require_spconv", lambda: None), \
                    mock.patch.object(bevfusion3d, "sha256_of", never), \
                    mock.patch.object(torch, "load", never), \
                    self.assertRaises(SystemExit) as e:
                bevfusion3d.load_model(path, "cpu")
        self.assertIn("needs a CUDA GPU", str(e.exception))
        self.assertNotIn(chr(10), str(e.exception))
        # A CUDA device name is not enough when torch sees no device to run on.
        with mock.patch.object(torch.cuda, "is_available", lambda: True), \
                mock.patch.object(torch.cuda, "device_count", lambda: 0), \
                self.assertRaises(SystemExit) as e:
            bevfusion3d.require_cuda("cuda")
        self.assertIn("needs a CUDA GPU", str(e.exception))

    def test_without_spconv_the_run_stops_in_one_line_before_any_frame(self):
        import contextlib
        import io
        import sys
        import tempfile
        from unittest import mock

        def never(frames, label_map, a):
            raise AssertionError("the adapter ran without spconv")
        with tempfile.TemporaryDirectory() as d:
            self._folder(d)
            with mock.patch.dict(sys.modules, {"spconv": None, "spconv.pytorch": None}), \
                    mock.patch.dict(an.ADAPTERS, {"lidar3d": never}), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as e:
                an.main(["--task", "lidar3d", "--images", d, "--dry-run", "--lidar-bevfusion"])
        text = str(e.exception)
        self.assertNotIn(chr(10), text)
        self.assertIn("needs spconv", text)
        self.assertIn(".venv-spconv", text)
        self.assertIn("Nothing was written", text)

    # ---------------------------------------------------------------- the adapter with the flag

    def _run_flag(self, plant, judge, n=6, total=10):
        """adapter_lidar3d with the flag, the detectors planted; records what
        track3d.link and track3d.left_out were called with."""
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest import mock
        import bevfusion3d
        import lidar3d
        import pointpillars
        import track3d
        data = _pcd([(0, 0, 0, 0)])
        frames = [{"index": i, "number": i, "name": "S-A-%06d.pcd" % (i + 1), "points": None,
                   "load": (lambda: data)} for i in range(n)]
        a = SimpleNamespace(model="m.pth", total_frames=total, wanted=None, lidar_min_score=None,
                            lidar_min_boxes=3, lidar_judge=True, lidar_bevfusion=True)

        def planted(source, floors):
            seen = {"k": 0}

            def detect(model, cloud, device="cpu", score_floor=0.1):
                floors.append(score_floor)
                k = seen["k"]
                seen["k"] += 1
                return [dict(b) for b in source.get(k, [])]
            return detect

        def refuse(*args, **kwargs):
            raise AssertionError("CenterPoint was loaded under --lidar-bevfusion")
        calls = {"link": [], "left_out": [], "det_floor": [], "pp_floor": [], "weights": []}
        real_link, real_left_out = track3d.link, track3d.left_out

        def link(found, poses, *args, **kwargs):
            calls["link"].append((args, kwargs))
            return real_link(found, poses, *args, **kwargs)

        def left_out(info, n_frames, *args, **kwargs):
            calls["left_out"].append(args)
            return real_left_out(info, n_frames, *args, **kwargs)

        def load(path, device="cpu"):
            calls["weights"].append(path)
            return object()
        err = io.StringIO()
        with mock.patch.object(lidar3d, "load_model", refuse), \
                mock.patch.object(lidar3d, "detect", refuse), \
                mock.patch.object(bevfusion3d, "load_model", load), \
                mock.patch.object(bevfusion3d, "detect", planted(plant, calls["det_floor"])), \
                mock.patch.object(pointpillars, "load_model", lambda path, dev="cpu": object()), \
                mock.patch.object(pointpillars, "detect", planted(judge, calls["pp_floor"])), \
                mock.patch.object(track3d, "sequence_poses",
                                  lambda clouds: ([np.eye(3)] * len(clouds),
                                                  [(1.0, 0.0)] * len(clouds))), \
                mock.patch.object(track3d, "link", link), \
                mock.patch.object(track3d, "left_out", left_out), \
                contextlib.redirect_stderr(err):
            tracks, totals = an.adapter_lidar3d(frames, self.LABELS, a)
        return tracks, totals, err.getvalue(), calls

    def test_floors_link_scores_and_sparse_keyframes_are_applied(self):
        import os
        import bevfusion3d
        import pipeline3d
        plant = {k: [_box("car", 0.0, 10.0, score=0.8),
                     _box("bicycle", 5.0, 5.0, score=0.9, size=(1.8, 0.6, 1.2)),
                     _box("pedestrian", -5.0, 5.0, score=0.6, size=(0.7, 0.7, 1.7))]
                 for k in range(6)}
        judge = {k: [_box("car", 0.0, 10.0, score=0.8)] for k in range(6)}
        tracks, totals, err, calls = self._run_flag(plant, judge)
        # linking from the flag's start and continue scores
        self.assertEqual(calls["link"], [((), {"start": 0.15, "floor": 0.12})])
        # the flag's floors for every track, whatever --lidar-min-score held
        self.assertTrue(calls["left_out"])
        for args in calls["left_out"]:
            self.assertEqual(args[0], {"vehicle": 0.55, "barrier": 0.40, "pedestrian": 0.45,
                                       "two_wheels": 0.45})
        self.assertEqual(args[0], pipeline3d.FLOORS)
        self.assertEqual([os.path.basename(p) for p in calls["weights"]], [bevfusion3d.WEIGHTS])
        self.assertEqual(set(calls["det_floor"]), {0.1})
        # Car: fused with the second model's box, (0.8 + 0.5 x 0.8) / 1.5 = 0.8.
        # Two_wheels, which the default leaves out: 0.9 / 1.5 = 0.6 over its floor 0.45.
        # Pedestrian found by BEVFusion alone: 0.6 / 1.5 = 0.4, under its floor 0.45.
        self.assertEqual(totals, {"Car": 1, "Two_wheels": 1})
        self.assertIn("1 best box under its group's score", err)
        self.assertIn("--lidar-bevfusion: 6 BEVFusion box(es) fused with a PointPillars box", err)
        # A car standing still on six frames is one keyframe, held until the outside shape.
        car = next(t for t in tracks if t["label_id"] == 1)["shapes"]
        self.assertEqual([(s["frame"], s["outside"]) for s in car], [(0, False), (6, True)])
        self.assertIn("written as 2 keyframe(s) for the 12 cuboid(s) they cover", err)

    def test_a_box_the_second_model_found_alone_cannot_confirm_itself(self):
        # A barrier BEVFusion sees on frames 0-2; on frames 3-5 only PointPillars sees it,
        # and those boxes (0.9 x 0.5 / 1.5 = 0.3) continue the same track. Asked on every
        # frame, the second model would confirm the track with its own boxes; asked on the
        # frames that hold a BEVFusion box, it has seen nothing there.
        size = (0.5, 2.4, 1.0)
        plant = {k: [_box("barrier", 3.0, 8.0, score=0.8, size=size)] for k in range(3)}
        judge = {k: [_box("barrier", 3.0, 8.0, score=0.9, size=size)] for k in range(3, 6)}
        _, totals, err, _ = self._run_flag(plant, judge)
        self.assertEqual(totals, {})
        self.assertIn("1 not seen by the second model", err)
        # A PointPillars box beside the BEVFusion box of frame 1 (not on it, so not fused
        # into it) confirms the track as it would without the flag.
        judge[1] = [_box("barrier", 3.6, 8.0, score=0.9, size=size)]
        _, totals, err, _ = self._run_flag(plant, judge)
        self.assertEqual(totals, {"Barrier": 1})
        self.assertNotIn("not seen by the second model", err)

    # ---------------------------------------------------------------- weights and imports

    def test_the_weights_are_checked_by_sha256_before_they_are_opened(self):
        import os
        import tempfile
        from unittest import mock
        import bevfusion3d
        import torch
        self.assertIn(bevfusion3d.WEIGHTS_SHA256[:8], bevfusion3d.WEIGHTS)
        self.assertEqual(len(bevfusion3d.WEIGHTS_SHA256), 64)

        def never(*args, **kwargs):
            raise AssertionError("a file with the wrong SHA-256 was opened as a checkpoint")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, bevfusion3d.WEIGHTS)
            with open(path, "wb") as fh:
                fh.write(b"not the weights")
            with mock.patch.object(bevfusion3d, "require_spconv", lambda: None), \
                    mock.patch.object(bevfusion3d, "require_cuda", lambda device=None: None), \
                    mock.patch.object(torch, "load", never), \
                    self.assertRaises(SystemExit) as e:
                bevfusion3d.load_model(path, "cuda")
            self.assertIn("refusing to load it", str(e.exception))
            self.assertIn(bevfusion3d.sha256_of(path), str(e.exception))
            with mock.patch.object(bevfusion3d, "require_spconv", lambda: None), \
                    mock.patch.object(bevfusion3d, "require_cuda", lambda device=None: None), \
                    self.assertRaises(SystemExit) as e:
                bevfusion3d.load_model(os.path.join(d, "missing.pth"), "cuda")
            self.assertIn("no weights", str(e.exception))

    def test_the_shipped_weights_file_matches_its_sha256(self):
        import os
        import bevfusion3d
        path = os.path.join(os.path.dirname(os.path.abspath(an.__file__)), "models",
                            bevfusion3d.WEIGHTS)
        if not os.path.exists(path):
            self.skipTest("the weights file is not in models/")
        self.assertEqual(bevfusion3d.sha256_of(path), bevfusion3d.WEIGHTS_SHA256)

    def test_spconv_and_the_flag_modules_are_imported_only_inside_functions(self):
        import ast
        import os
        here = os.path.dirname(os.path.abspath(an.__file__))

        def top_and_all(name):
            with open(os.path.join(here, name), encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), name)

            def names(nodes):
                out = set()
                for n in nodes:
                    if isinstance(n, ast.Import):
                        out |= {al.name.split(".")[0] for al in n.names}
                    elif isinstance(n, ast.ImportFrom) and n.module:
                        out.add(n.module.split(".")[0])
                return out
            return names(tree.body), names(ast.walk(tree))
        top, every = top_and_all("annotate.py")
        self.assertFalse({"bevfusion3d", "pipeline3d", "spconv"} & top)
        self.assertTrue({"bevfusion3d", "pipeline3d"} <= every)
        top, every = top_and_all("bevfusion3d.py")
        self.assertNotIn("spconv", top)
        self.assertNotIn("torch", top)
        self.assertIn("spconv", every)
        top, _ = top_and_all("pipeline3d.py")
        self.assertFalse({"spconv", "torch", "bevfusion3d"} & top)

    def test_a_run_without_the_flag_never_imports_them(self):
        import json
        import os
        import subprocess
        import sys
        here = os.path.dirname(os.path.abspath(an.__file__))
        code = "\n".join([
            "import sys, json",
            "sys.path.insert(0, %r)" % here,
            "from types import SimpleNamespace",
            "from unittest import mock",
            "import numpy as np",
            "import annotate as an, lidar3d, pointpillars, track3d",
            "box = {'label': 'car', 'score': 0.9, 'centre': (0.0, 10.0, -1.0),",
            "       'size': (4.5, 1.9, 1.6), 'yaw': 0.0, 'velocity': (0.0, 0.0)}",
            "frames = [{'index': i, 'name': 'S-A-%06d.pcd' % i, 'points': None,",
            "           'load': (lambda: b'')} for i in range(4)]",
            "a = SimpleNamespace(model='m.pth', total_frames=4, wanted=None, lidar_min_score=None,",
            "                    lidar_min_boxes=3, lidar_judge=False)",
            "with mock.patch.object(an, 'lidar_clouds', lambda part: [None] * len(part)), \\",
            "        mock.patch.object(lidar3d, 'load_model', lambda p, d='cpu': object()), \\",
            "        mock.patch.object(lidar3d, 'detect', lambda m, c, d='cpu': [dict(box)]), \\",
            "        mock.patch.object(track3d, 'sequence_poses',",
            "                          lambda c: ([np.eye(3)] * len(c), [(1.0, 0.0)] * len(c))):",
            "    tracks, totals = an.adapter_lidar3d(frames, {'Car': 1}, a)",
            "print(json.dumps({'totals': totals, 'loaded': sorted(m for m in sys.modules",
            "                  if m.split('.')[0] in ('bevfusion3d', 'pipeline3d', 'spconv', 'cumm'))}))",
        ])
        got = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                             timeout=300)
        self.assertEqual(got.returncode, 0, got.stderr[-2000:])
        out = json.loads(got.stdout.strip().splitlines()[-1])
        self.assertEqual(out, {"totals": {"Car": 1}, "loaded": []})

    # ---------------------------------------------------------------- pipeline3d, step by step

    def test_fusion_with_no_weight_on_the_second_model_changes_nothing(self):
        import pipeline3d
        det = [_box("car", 0.0, 10.0, score=0.7), _box("traffic_cone", 2.0, 2.0, score=0.5),
               _box("barrier", 5.0, 5.0, score=0.3, size=(0.5, 2.4, 1.0))]
        pp = [_box("car", 0.1, 10.0, score=0.9), _box("pedestrian", 9.0, 9.0, score=0.9)]
        boxes, backed = pipeline3d.fuse_sweep(det, pp, pp_weight=0.0, score_floor=0.1)
        self.assertEqual(boxes, det)
        self.assertEqual(backed, [True, True, True])

    def test_fusion_of_a_pair_and_of_boxes_found_once(self):
        import math
        import pipeline3d
        det = [_box("car", 10.0, 0.0, score=0.6), _box("car", 30.0, 0.0, score=0.3)]
        pp = [_box("car", 10.2, 0.0, score=0.9, yaw=math.pi),           # the same car, turned round
              _box("truck", 30.0, 0.1, score=0.8),                       # the same group: vehicle
              _box("barrier", 5.0, 5.0, score=0.9, size=(0.5, 2.4, 1.0)),
              _box("pedestrian", 40.0, 0.0, score=0.1, size=(0.7, 0.7, 1.7))]
        stats = {}
        boxes, backed = pipeline3d.fuse_sweep(det, pp, score_floor=0.1, stats=stats)
        self.assertEqual(stats, {"fused_pairs": 2, "sweeps": 1})
        by_score = [(b["label"], round(b["score"], 6)) for b in boxes]
        # (0.6 + 0.5 x 0.9) / 1.5 = 0.7; (0.3 + 0.5 x 0.8) / 1.5 = 0.466667, labelled by the
        # heavier box, the truck (0.4 against 0.3); the barrier alone 0.45 / 1.5 = 0.3; the
        # pedestrian alone 0.05 / 1.5, under the floor.
        self.assertEqual(by_score, [("car", 0.7), ("truck", 0.466667), ("barrier", 0.3)])
        self.assertEqual(backed, [True, True, False])
        car = boxes[0]
        w1, w2 = 0.6, 0.45
        self.assertAlmostEqual(car["centre"][0], (w1 * 10.0 + w2 * 10.2) / (w1 + w2))
        self.assertAlmostEqual(car["yaw"], 0.0)               # the turned box does not swing it
        self.assertEqual(boxes[2]["centre"], (5.0, 5.0, -1.0))  # one box keeps its geometry

    def test_fusion_never_joins_two_boxes_of_one_model(self):
        import pipeline3d
        det = [_box("car", 10.0, 0.0, score=0.8), _box("truck", 10.0, 0.0, score=0.7)]
        boxes, backed = pipeline3d.fuse_sweep(det, [], score_floor=None)
        self.assertEqual([b["label"] for b in boxes], ["car", "truck"])
        self.assertEqual(backed, [True, True])

    def test_fuse_sequence_records_which_boxes_hold_a_detector_box(self):
        import pipeline3d
        det = [[_box("car", 10.0, 0.0, score=0.6)], []]
        pp = [[], [_box("car", 10.0, 0.0, score=0.9)]]
        sweeps, backing = pipeline3d.fuse_sequence(det, pp, 0.1)
        self.assertEqual([[backing[id(b)][1] for b in sw] for sw in sweeps], [[True], [False]])
        with self.assertRaises(ValueError):
            pipeline3d.fuse_sequence(det, pp[:1])

    @staticmethod
    def _track(boxes, group="vehicle"):
        """A linked track (track3d.link's form) in a still world: identity poses."""
        items = [(k, b, np.array(b["centre"][:2], np.float64), b["yaw"]) for k, b in boxes]
        return {"items": items, "group": group}, [np.eye(3)] * (boxes[-1][0] + 1)

    def test_with_every_box_and_no_anchor_describe_is_the_tool_s_own(self):
        import pipeline3d
        import track3d
        boxes = [(0, _box("car", 0.0, 10.0, score=0.9)), (1, _box("car", 0.5, 10.0, score=0.4)),
                 (3, _box("truck", 1.0, 10.1, score=0.6, size=(6.0, 2.2, 2.4))),
                 (4, _box("car", 1.5, 10.0, score=0.7, size=(4.9, 2.0, 1.7)))]
        for group in ("vehicle", "barrier"):
            t, poses = self._track(boxes, group)
            self.assertEqual(pipeline3d.track_boxes(t, poses, top_k=None),
                             track3d.track_boxes(t, poses))
            self.assertEqual(pipeline3d.describe(t, poses, top_k=None, anchor=False),
                             track3d.describe(t, poses))

    def test_the_size_comes_from_the_three_best_boxes(self):
        import pipeline3d
        import track3d
        sizes = [(4.0, 1.8, 1.5), (4.2, 1.8, 1.5), (5.0, 2.0, 1.6), (5.1, 2.0, 1.6), (5.2, 2.1, 1.6)]
        scores = [0.9, 0.9, 0.3, 0.3, 0.95]
        boxes = [(k, _box("car", 0.0, 10.0, score=s, size=z)) for k, (s, z) in enumerate(zip(scores, sizes))]
        t, poses = self._track(boxes)
        rows = pipeline3d.track_boxes(t, poses)
        want = track3d.locked_size([t["items"][i] for i in (0, 1, 4)])
        self.assertEqual({r[4] for r in rows}, {want})
        self.assertEqual(pipeline3d.top_k_items(t["items"], 3), [t["items"][i] for i in (0, 1, 4)])
        self.assertEqual(pipeline3d.top_k_items(t["items"], 9), t["items"])
        with self.assertRaises(ValueError):
            pipeline3d.top_k_items(t["items"], 0)

    def test_the_corner_nearest_the_sensor_stays_put(self):
        import pipeline3d
        # The detector saw a 4 m car 10 m ahead along x; the track's size is 5 m.
        row = (0, 10.0, 0.0, -1.0, (5.0, 2.0, 1.6), 0.0, False)
        items = [(0, _box("car", 10.0, 0.0, size=(4.0, 2.0, 1.6)), (10.0, 0.0), 0.0)]
        got = pipeline3d.anchor_rows([row], items, [np.eye(3)])
        self.assertAlmostEqual(got[0][1], 10.5)       # near end stays at 8 m, the box grows away
        self.assertAlmostEqual(got[0][2], 0.0)
        self.assertEqual(got[0][3:], row[3:])
        # A gap-filled frame takes the move of the detected frames around it.
        rows = [(0, 10.0, 0.0, -1.0, (5.0, 2.0, 1.6), 0.0, False),
                (1, 11.0, 0.0, -1.0, (5.0, 2.0, 1.6), 0.0, True),
                (2, 12.0, 0.0, -1.0, (5.0, 2.0, 1.6), 0.0, False)]
        items = [(0, _box("car", 10.0, 0.0, size=(4.0, 2.0, 1.6)), (10.0, 0.0), 0.0),
                 (2, _box("car", 12.0, 0.0, size=(5.0, 2.0, 1.6)), (12.0, 0.0), 0.0)]
        got = pipeline3d.anchor_rows(rows, items, [np.eye(3)] * 3)
        self.assertEqual([round(r[1], 6) for r in got], [10.5, 11.25, 12.0])

    def test_short_low_scoring_tracks(self):
        import pipeline3d
        floors = pipeline3d.FLOORS
        self.assertTrue(pipeline3d.short_low_score({"group": "vehicle", "n": 4, "max": 0.74}, floors))
        self.assertFalse(pipeline3d.short_low_score({"group": "vehicle", "n": 5, "max": 0.74}, floors))
        self.assertFalse(pipeline3d.short_low_score({"group": "vehicle", "n": 4, "max": 0.75}, floors))
        self.assertTrue(pipeline3d.short_low_score({"group": "barrier", "n": 1, "max": 0.59}, floors))
        self.assertFalse(pipeline3d.short_low_score({"group": "barrier", "n": 1, "max": 0.9},
                                                    dict(floors, barrier=None)))

    def test_confirm_rows_keep_the_detector_s_frames_only(self):
        import pipeline3d
        a, b = _box("car", 0.0, 10.0), _box("car", 0.0, 10.0)
        items = [(0, a, (0.0, 10.0), 0.0), (2, b, (0.0, 10.0), 0.0)]
        rows = [(0, 0.0, 10.0, -1.0, (4.5, 1.9, 1.6), 0.0, False),
                (1, 0.0, 10.0, -1.0, (4.5, 1.9, 1.6), 0.0, True),
                (2, 0.0, 10.0, -1.0, (4.5, 1.9, 1.6), 0.0, False)]
        backing = {id(a): (a, True), id(b): (b, False)}
        self.assertEqual(pipeline3d.confirm_rows(rows, items, backing), rows[:1])
        with self.assertRaises(ValueError):
            pipeline3d.confirm_rows(rows, items, {id(a): (a, True)})

    def test_a_track_standing_still_is_written_at_one_centre(self):
        import pipeline3d
        boxes = [(k, _box("car", 10.0 + d, 0.0, score=s))
                 for k, (d, s) in enumerate([(0.0, 0.9), (0.2, 0.5), (-0.1, 0.8), (0.1, 0.7)])]
        t, poses = self._track(boxes)
        rows = pipeline3d.track_boxes(t, poses, top_k=None)
        runs = [rows[:2], rows[2:]]
        got = pipeline3d.static_runs(runs, rows, t["items"], poses)
        centre = pipeline3d.standing_centre(t["items"])
        self.assertEqual([r[1] for run in got for r in run], [float(centre[0])] * 4)
        self.assertEqual([len(r) for r in got], [2, 2])
        self.assertEqual([r[3:] for run in got for r in run], [r[3:] for r in rows])
        # Spread past 0.5 m, or a moving track: the stretches come back as they were.
        far = [(k, _box("car", 10.0 + d, 0.0)) for k, d in enumerate([0.0, 0.0, 0.0, 1.2])]
        t2, poses2 = self._track(far)
        rows2 = pipeline3d.track_boxes(t2, poses2, top_k=None)
        self.assertIs(pipeline3d.static_runs([rows2], rows2, t2["items"], poses2)[0], rows2)
        moving = [(k, _box("car", 10.0 + 5.0 * k, 0.0)) for k in range(4)]
        t3, poses3 = self._track(moving)
        rows3 = pipeline3d.track_boxes(t3, poses3, top_k=None)
        runs3 = [rows3]
        self.assertIs(pipeline3d.static_runs(runs3, rows3, t3["items"], poses3), runs3)

    def test_the_range_once_more(self):
        import pipeline3d

        def row(k, x, made=False):
            return (k, x, 0.0, -1.0, (0.5, 2.4, 1.0), 0.0, made)
        inside = [row(0, 29.0), row(1, 29.5)]
        self.assertIs(pipeline3d.range_guard([inside], 30.0)[0], inside)
        got = pipeline3d.range_guard([[row(0, 29.0), row(1, 30.2), row(2, 29.9)]], 30.0)
        self.assertEqual(got, [[row(0, 29.0)], [row(2, 29.9)]])         # cut in two
        self.assertEqual(pipeline3d.range_guard([[row(0, 30.3)]], 30.0), [])    # emptied
        self.assertEqual(pipeline3d.range_guard([[row(0, 30.3), row(1, 29.0, True)]], 30.0), [])

    def test_the_fewest_keyframes(self):
        import math
        import pipeline3d
        line = np.array([[10.0 + k, 0.0, -1.0, 4.5, 1.9, 1.6, 0.0] for k in range(6)])
        self.assertEqual(pipeline3d.select_keyframes(line), [0, 5])
        still = np.array([[10.0, 0.0, -1.0, 4.5, 1.9, 1.6, 0.0]] * 6)
        self.assertEqual(pipeline3d.select_keyframes(still), [0])
        bend = line.copy()
        bend[3, 1] = 0.5                       # 0.5 m off the line: over half the 0.3 m tolerance
        keep = pipeline3d.select_keyframes(bend)
        self.assertIn(3, keep)
        rng = np.random.default_rng(81)
        walk = np.cumsum(rng.normal(0.0, 0.1, (25, 7)), axis=0)
        self.assertEqual(pipeline3d.select_keyframes(walk, max_bytes=1),
                         pipeline3d.select_keyframes(walk))
        self.assertEqual(pipeline3d.KEYFRAME_TOLERANCE,
                         {"centre": 0.15, "z": 0.15, "side": 0.1, "yaw": 0.5 * math.radians(10.0)})

    def test_close_sparse_ends_with_an_outside_shape_unless_the_job_ends(self):
        import pipeline3d
        shapes = [ck.tracked_shape(k, "cuboid", ck.cuboid_3d_points((10.0, 0.0, -1.0), (0.0, 0.0, 0.0),
                                                                   (4.5, 1.9, 1.6)))
                  for k in range(3, 7)]
        got = pipeline3d.close_sparse(shapes, 10)
        self.assertEqual([(s["frame"], s["outside"]) for s in got], [(3, False), (7, True)])
        self.assertEqual(got[1]["points"], got[0]["points"])
        got = pipeline3d.close_sparse(shapes, 7)
        self.assertEqual([(s["frame"], s["outside"]) for s in got], [(3, False)])
        with self.assertRaises(ValueError):
            pipeline3d.close_sparse(shapes[:1] + shapes[2:], 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
