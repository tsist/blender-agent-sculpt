"""Pure NumPy regressions for interrupted solves and opt-in edge fitting."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from test_edges import Engine, config, exact, mesh, strip
from test_fields import config as layer_config, field, layers, move, transfer
from sculpt_studio.edges import SolveError


def curve(**kwargs):
    return dict(id="curve", kind="field", region="pair", knots=[[0, [.46, 0, 0]]], **kwargs)


class Partial(unittest.TestCase):
    def setUp(self):
        self.c = strip()
        self.conf = config(max_mm=1.)
        self.engine = Engine(self.c, self.conf)
        self.left = exact("left", 0, [.04, 0, 0])
        self.bad = exact("right", 4, [-.51, 0, 0])
        self.fixed = exact("right", 4, [-.05, 0, 0])
        self.upper = exact("upper", 5, [0, 0, .04])

    def test_failed_first_middle_last_only_retries_conflict(self):
        for position in range(3):
            with self.subTest(position=position):
                e = Engine(self.c, self.conf)
                steps = [self.left, self.upper]
                steps.insert(position, self.bad)
                with self.assertRaisesRegex(SolveError, "right: Edge 3 to 4 length ratio 0.49") as err:
                    e.solve(steps)
                self.assertEqual(err.exception.retained, ["left", "upper"])
                self.assertEqual(err.exception.blocked, ["right"])
                self.assertEqual(e.cache, {})
                steps[position] = self.fixed
                with patch.object(e, "_calculate", wraps=e._calculate) as compute:
                    actual, _, plan = e.solve(steps)
                    self.assertEqual(compute.call_count, 1)
                self.assertEqual([s["id"] for s in plan["steps"] if not s["cached"]], ["right"])
                np.testing.assert_equal(actual, Engine(self.c, self.conf).solve(steps)[0])
                self.assertFalse(e.partial)
                np.testing.assert_equal(self.c.p, strip().p)

    def test_previous_complete_snapshot_survives_repeated_failures(self):
        accepted = [exact("left", 0, [.1, 0, 0]), self.fixed]
        e = self.engine
        delta = e.solve(accepted)[0]
        original = e.cache
        for step in (self.upper, self.left, self.upper):
            with self.assertRaises(SolveError):
                e.solve([self.bad, step])
            self.assertIs(e.cache, original)
            self.assertEqual(list(e.partial), [step["id"]])
        with patch.object(e, "_calculate", side_effect=AssertionError("Prior solve lost")):
            np.testing.assert_equal(e.solve(accepted)[0], delta)
        self.assertFalse(e.partial)

    def test_brush_footprint_and_neighbor_checks(self):
        brush = dict(id="pull", kind="grab", seeds=[4], delta_mm=[-.51, 0, 0], radius_mm=0.)
        neighbor = exact("adjacent", 3, [.1, 0, 0])
        with self.assertRaises(SolveError) as err:
            self.engine.solve([brush, neighbor, self.left])
        self.assertEqual(err.exception.retained, ["left"])
        self.assertEqual(err.exception.blocked, ["pull", "adjacent"])
        # Reusable point edits must pass new incident edge checks on replay.
        with self.assertRaisesRegex(SolveError, "left: Edge"):
            self.engine.solve([exact("shift", 1, [-.25, 0, 0]), self.left])

    def test_failed_support_blocks_transitive_dependents(self):
        e = Engine(layers(), layer_config())
        bad = dict(id="tip", kind="exact", deltas=[[14, [-.51, 0, 0]]])
        copy = dict(id="copy", kind="transfer", pairs=[[14, 29]])
        steps = [bad, copy, move(29, .01, "tail"), move(0)]
        with self.assertRaises(SolveError) as err:
            e.solve(steps)
        self.assertEqual(err.exception.retained, ["move"])
        self.assertEqual(err.exception.blocked, ["tip", "copy", "tail"])
        steps[0] = move(14, label="tip")
        d, _, report = e.solve(steps)
        self.assertEqual([row["cached"] for row in report["steps"]], [False, False, False, True])
        self.assertAlmostEqual(d[29, 1], .06)

    def test_partial_changed_inactive_point_expands_field_and_invalidates_transfer(self):
        e = Engine(layers(), layer_config())
        profile = field(knots=[[0, [0, .1, 0]]], center_mm=[0, 0, 2], radius_mm=2.)
        steps = [profile, transfer(), move(0, .9, "bad")]
        with self.assertRaises(SolveError) as err:
            e.solve(steps)
        self.assertEqual(err.exception.retained, ["profile", "layer"])
        steps = [exact("tip", 14, [-.15, 0, 0]), profile, transfer()]
        d, _, report = e.solve(steps)
        self.assertFalse(any(row["cached"] for row in report["steps"]))
        self.assertGreater(d[14, 1], 0.)
        np.testing.assert_equal(d, Engine(layers(), layer_config()).solve(steps)[0])

    def test_accumulated_rigid_group_revalidated_on_partial_hit(self):
        drift = exact("drift", 1, [0, .04, 0])
        with self.assertRaises(SolveError):
            self.engine.solve([drift, self.bad])
        guard = dict(id="guard", kind="field", region="edit", rigid=["pair"],
                     bounds_mm=[-1, 1], knots=[[0, [0, 0, 0]]], positive=[[0, [0, .02, 0]]],
                     origin_mm=[2, 0, 0], blend_mm=.5)
        with self.assertRaisesRegex(SolveError, "drift: Rigid group distorted"):
            self.engine.solve([guard, drift])
        self.assertEqual(list(self.engine.partial), ["guard"])


class Adaptation(unittest.TestCase):
    def setUp(self):
        self.conf = config(max_mm=1.)
        self.engine = Engine(strip(), self.conf)
        self.policy = dict(ids=["curve"])

    def test_opt_in_relative_floor_and_exact_replay(self):
        safe = exact("safe", 4, [0, .03, 0])
        other = dict(id="other", kind="smooth", path=[7, 8, 9], strength=.03)
        steps = [safe, curve(strength=.95, rigid=["pair"]), other]
        before = deepcopy(steps)
        policy = dict(ids=["curve", "other"])
        with self.assertRaisesRegex(SolveError, "curve: Edge"):
            self.engine.solve(steps)
        d, _, plan = self.engine.solve(steps, adapt=policy)
        self.assertEqual(steps, before)
        self.assertEqual(plan["follow_core"], [1, 6])
        self.assertAlmostEqual(d[1, 0], d[6, 0])
        self.assertEqual([row["cached"] for row in plan["steps"]], [True, False, True])
        fit, = plan["adjustments"]
        self.assertEqual((fit["id"], fit["kind"], fit["original"]), ("curve", "field", .95))
        self.assertIn("length ratio", fit["cause"])
        self.assertTrue(.65*.95 <= fit["adjusted"] < .95)
        replay = [safe, dict(steps[1], strength=fit["adjusted"]), other]
        np.testing.assert_equal(d, Engine(strip(), self.conf).solve(replay)[0])
        json.dumps(plan, allow_nan=False)
        fit["adjusted"] = 0
        again = self.engine.solve(steps, adapt=policy)[2]
        self.assertTrue(all(s["cached"] for s in again["steps"]))
        self.assertGreater(again["adjustments"][0]["adjusted"], 0)
        for mode in (None, dict(ids=["other"]), dict(ids=["curve"], minimum=.99)):
            with self.assertRaisesRegex(SolveError, "curve: Edge"):
                self.engine.solve(steps, adapt=mode)

    def test_neighbor_change_can_restore_full_strength(self):
        e = self.engine
        step = curve()
        self.assertTrue(e.solve([step], adapt=self.policy)[2]["adjustments"])
        shift = dict(id="neighbors", kind="exact", deltas=[[i, [.09, 0, 0]] for i in [0, 5, 2, 7]])
        d, _, report = e.solve([shift, step], adapt=self.policy)
        self.assertFalse(report["adjustments"])
        self.assertFalse(report["steps"][1]["cached"])
        self.assertAlmostEqual(d[1, 0], .46)
        np.testing.assert_equal(d, Engine(strip(), self.conf).solve([shift, step])[0])

    def test_line_recomputes_iterations_and_holds_anchors(self):
        for op in (dict(kind="align", targets=[[1, [1.25, 0, 0]]], iterations=2, strength=.8),
                   dict(kind="width", peer=[5, 6, 7], width_mm=.55)):
            with self.subTest(op=op):
                step = dict(id="curve", path=[0, 1, 2], anchors=[0, 2], **op)
                d, _, report = self.engine.solve([step], adapt=self.policy)
                fit, = report["adjustments"]
                np.testing.assert_equal(d[[0, 2, 5, 6, 7]], 0.)
                manual = dict(step, strength=fit["adjusted"])
                np.testing.assert_equal(d, Engine(strip(), self.conf).solve([manual])[0])

    def test_relax_and_smooth_preserve_endpoints_on_nonuniform_path(self):
        for kind, xy in (("arc_relax", [.54, 0]), ("smooth", [.8, -.8])):
            with self.subTest(kind=kind):
                c = strip()
                c.p[1, :2] = xy
                step = dict(id="curve", kind=kind, path=[0, 1, 2], strength=1.)
                e = Engine(c, self.conf)
                d, _, report = e.solve([step], adapt=dict(ids=["curve"], minimum=.4))
                fit, = report["adjustments"]
                self.assertTrue(.4 <= fit["adjusted"] < 1.)
                np.testing.assert_equal(d[[0, 2]], 0.)
                manual = dict(step, strength=fit["adjusted"])
                np.testing.assert_equal(d, Engine(c, self.conf).solve([manual])[0])

    def test_multiple_conflicts_fit_in_recipe_order_without_replaying_prefix(self):
        tip = dict(id="tip", kind="align", path=[3, 4], targets=[[4, [3.54, 0, 0]]])
        steps = [exact("prefix", 9, [0, .01, 0]), curve(), tip]
        calls = []
        compute = self.engine._calculate

        def trace(p, op):
            calls.append(op["id"])
            return compute(p, op)

        with patch.object(self.engine, "_calculate", trace):
            d, _, report = self.engine.solve(steps, adapt=dict(ids=["tip", "curve"]))
        self.assertEqual(calls.count("prefix"), 1)
        self.assertEqual([fit["id"] for fit in report["adjustments"]], ["curve", "tip"])
        for step, fit in zip(steps[1:], report["adjustments"]):
            step["strength"] = fit["adjusted"]
        np.testing.assert_equal(d, Engine(strip(), self.conf).solve(steps)[0])

    def test_adapted_step_retained_on_later_failure(self):
        e = self.engine
        with self.assertRaisesRegex(SolveError, "right: Edge") as raised:
            e.solve([curve(), exact("right", 4, [-.51, 0, 0])], adapt=self.policy)
        self.assertEqual([item["id"] for item in raised.exception.adjustments], ["curve"])
        self.assertLess(raised.exception.adjustments[0]["adjusted"], 1.)
        raised.exception.adjustments[0]["adjusted"] = -1.
        with patch.object(e, "_calculate", wraps=e._calculate) as compute:
            _, _, report = e.solve([curve(), exact("right", 4, [-.05, 0, 0])], adapt=self.policy)
            self.assertEqual(compute.call_count, 1)
        self.assertEqual(len(report["adjustments"]), 1)
        self.assertTrue(report["steps"][0]["cached"])

    def test_never_adjust_depth_or_ignore_support_change(self):
        points = [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
                  [.2, .2, .25], [1.2, .2, .25], [.2, 1.2, .25]]
        c = mesh(points, [[0, 1, 2, 3], [4, 5, 6]])
        cfg = dict(allow="all", regions=dict(all=dict(ids=list(range(7))), sheet=dict(ids=[4, 5, 6])))
        e = Engine(c, cfg)
        fit = dict(id="seat", kind="project", region="sheet", faces=[0], axis=[0, 0, -1], gap_mm=-.1)
        with self.assertRaisesRegex(ValueError, "seat"):
            e.solve([fit], adapt=dict(ids=["seat"]))
        with self.assertRaises(SolveError):
            e.solve([fit, exact("bad", 0, [5, 0, 0])])
        lift = dict(id="raise", kind="grab", seeds=[0, 1, 2, 3], delta_mm=[0, 0, .1], radius_mm=0.)
        d, _, plan = e.solve([lift, fit])
        np.testing.assert_allclose(d[4:, 2], -.05)
        self.assertFalse(plan["steps"][1]["cached"])
        self.assertEqual(plan["steps"][1]["depends_on"], ["raise"])

    def test_non_stretch_failures_never_trigger_fitting(self):
        for conf, step, cause in [
            (config(max_mm=.4), curve(), "displacement"),
            (self.conf, curve(max_mm=.3), "displacement"),
            (config(max_mm=2.), dict(curve(), knots=[[0, [1.3, 0, 0]]]), "overturned"),
            (config(fixed=["pair"]), curve(), "Empty editable"),
            (self.conf, curve(rigid=["end"]), "Rigid group"),
        ]:
            e = Engine(strip(), conf)
            with self.subTest(step=step), patch.object(e, "_adjust", side_effect=AssertionError()):
                with self.assertRaisesRegex(SolveError, cause):
                    e.solve([step], adapt=self.policy)

    def test_bad_policy_rejected_even_when_no_conflict(self):
        e = self.engine
        steps = [curve(strength=.1), exact("precise", 4, [0, .03, 0])]
        for invalid in (False, {}, dict(ids=[]), dict(ids=["curve", "curve"]), dict(ids=["precise"]),
                        dict(ids=["unknown"]), dict(ids=["curve"], extra=True),
                        *(dict(ids=["curve"], minimum=x) for x in (0, 1, True, -1, float("nan")))):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                e.solve(steps, adapt=invalid)
        self.assertFalse(e.solve(steps, adapt=self.policy)[2]["adjustments"])


if __name__ == "__main__":
    unittest.main()
