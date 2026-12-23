"""Run with the bundled interpreter, -B tests/sculpt_studio/test_edges.py."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from agent_sculpt_batch.mesh import Cage
from agent_sculpt_batch.solver import solve
from sculpt_studio.edges import Engine


def mesh(points, polygons, **kwargs):
    edges = sorted({tuple(sorted(pair)) for row in polygons for pair in zip(row, row[1:]+row[:1])})
    return Cage(points, edges, sum(polygons, []), np.cumsum([0]+list(map(len, polygons[:-1]))), **kwargs)


def strip(**kwargs):
    xyz = [[x, y, 0.] for y in (0., 1.) for x in (0., .8, 2., 3., 4.)]
    return mesh(xyz, [[i, i+1, i+6, i+5] for i in range(4)], **kwargs)


def config(**kwargs):
    regions = dict(edit=dict(ids=list(range(10))), end=dict(ids=[0, 4]), pair=dict(ids=[1, 6]))
    return dict(allow="edit", regions=regions, **kwargs)


def exact(label, index, delta):
    return dict(id=label, kind="exact", deltas=[[index, delta]])


class Edges(unittest.TestCase):
    def test_rigid_core_stays_rigid_across_steps(self):
        c = strip()
        engine = Engine(c, config())
        follow = dict(id="guard", kind="follow", region="pair",
                      delta_mm=[0., .05, 0.], fade_mm=0.)
        drift = exact("bad", 1, [0., .04, 0.])
        with self.assertRaisesRegex(ValueError, "Rigid group distorted"):
            engine.solve([follow, drift])
        with self.assertRaisesRegex(ValueError, "Rigid group distorted"):
            engine.solve([drift, follow])
        drift["deltas"].append([6, [0., .04, 0.]])
        d, _, report = engine.solve([follow, drift])
        np.testing.assert_allclose(d[[1, 6], 1], .09)
        self.assertEqual(report["follow_core"], [1, 6])

    def test_path_and_order(self):
        c = strip()
        engine = Engine(c, config())
        path = [4, 3, 2, 1, 0]
        relax = dict(id="space", kind="arc_relax", path=path, strength=1., anchors=[2])
        align = dict(id="bend", kind="align", path=path, targets=[[2, [2., .2, 0.]]])
        smooth = dict(id="arc", kind="smooth", path=path, strength=.5)
        delta, _, log = engine.solve([relax, align, smooth])
        self.assertAlmostEqual(delta[1, 0], .2)
        self.assertAlmostEqual(delta[2, 1], .15)
        np.testing.assert_equal(delta[[0, 4]], 0)
        self.assertEqual(log["steps"][1]["depends_on"], ["space"])
        self.assertEqual(log["steps"][2]["depends_on"], ["bend"])
        self.assertEqual(log["covered"], [1, 2, 3])
        self.assertEqual(len(log["allowed"]), 10)
        self.assertEqual(log["local_edge_mm"], 1.)
        json.dumps(log, allow_nan=False)
        np.testing.assert_equal(c.p, strip().p)

    def test_nonuniform_spacing_and_sharp_anchors(self):
        c = strip()
        c.p[2, 1] += .2
        step = dict(id="arc", kind="smooth", path=list(range(5)), anchors=[2], iterations=3)
        d, _, _ = Engine(c, config()).solve([step])
        np.testing.assert_equal(d[[0, 2, 4]], 0)
        self.assertGreater(d[1, 1], 0.)
        np.testing.assert_allclose(d[:, 0], 0., atol=.01)
        np.testing.assert_allclose(Engine(strip(), config()).solve([step])[0], 0., atol=1e-14)

    def test_width(self):
        c = strip()
        width = dict(id="w", kind="width", path=list(range(5)), peer=list(range(5, 10)),
                     width_mm=[1., .9, .85, .9, 1.], anchors=[0, 4])
        d, _, r = Engine(c, config(fixed=["end"])).solve([width])
        np.testing.assert_allclose(d[:5, 1], [0., .1, .15, .1, 0.])
        np.testing.assert_equal(d[5:], 0.)
        self.assertEqual(r["fixed_inside"], [0, 4])
        self.assertEqual(r["moved"], [1, 2, 3])

    def test_replacement_undo_and_atomic_errors(self):
        c = strip()
        engine = Engine(c, config())
        a = exact("a", 1, [0., .1, 0.])
        b = exact("b", 4, [0., 0., .1])
        s = dict(id="arc", kind="smooth", path=[0, 1, 2])
        steps = [a, b, s]
        orig, _, _ = engine.solve(steps)
        self.assertTrue(all(i["cached"] for i in engine.solve(steps)[2]["steps"]))
        a["deltas"][0][1][1] = .15
        changed, _, log = engine.solve(steps)
        self.assertFalse(np.array_equal(orig, changed))
        self.assertEqual([i["cached"] for i in log["steps"]], [False, True, False])
        np.testing.assert_equal(changed, Engine(c, config()).solve(steps)[0])
        with self.assertRaisesRegex(ValueError, "duplicate|Duplicate"):
            engine.solve([a, b, a])
        self.assertTrue(all(i["cached"] for i in engine.solve(steps)[2]["steps"]))
        d, _, log = engine.solve([b, s])
        self.assertEqual([i["cached"] for i in log["steps"]], [True, False])
        np.testing.assert_equal(d, Engine(c, config()).solve([b, s])[0])
        np.testing.assert_equal(engine.solve([])[0], 0.)

    def test_cache_cannot_bypass_changed_neighbor(self):
        e = Engine(strip(), config())
        a = exact("a", 0, [.2, 0., 0.])
        b = exact("b", 1, [-.2, 0., 0.])
        e.solve([b])
        with self.assertRaisesRegex(ValueError, "b: Edge"):
            e.solve([a, b])

    def test_brush_frontier_and_normal_dependencies(self):
        c = strip()
        change_neighbor = exact("a", 0, [.1, 0., .04])
        grab = dict(id="b", kind="grab", seeds=[1], delta_mm=[0., .1, 0.])
        for brush, reuse in [
            (dict(grab, radius_mm=0.), True),
            (dict(grab, metric="rings", rings=0), True),
            (dict(grab, radius_mm=.75), False),
            (dict(grab, radius_mm=.75, metric="sphere"), False),
            (dict(id="b", kind="grab", seeds=[1], direction="normal", distance_mm=.05,
                  radius_mm=0.), False),
        ]:
            with self.subTest(brush=brush):
                engine = Engine(c, config())
                engine.solve([brush])
                delta, _, report = engine.solve([change_neighbor, brush])
                self.assertEqual(report["steps"][1]["cached"], reuse)
                expected = Engine(c, config()).solve([change_neighbor, brush])[0]
                np.testing.assert_equal(delta, expected)

    def test_projection_tracks_support(self):
        points = [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
                  [.2, .2, .25], [1.2, .2, .25], [.2, 1.2, .25]]
        c = mesh(points, [[0, 1, 2, 3], [4, 5, 6]])
        conf = dict(allow="whole", regions={"whole": {"ids": list(range(7))}, "sheet":{"ids": [4, 5, 6]}})
        e = Engine(c, conf)
        step = dict(id="fit", kind="project", region="sheet", faces=[0], axis=[0, 0, -1], gap_mm=-.1)
        d, _, _ = e.solve([step])
        np.testing.assert_allclose(d[4:, 2], -.15)
        lift = dict(id="lift", kind="grab", seeds=[0, 1, 2, 3], delta_mm=[0., 0., .1], radius_mm=0.)
        d, _, r = e.solve([lift, step])
        np.testing.assert_allclose(d[4:, 2], -.05)
        self.assertEqual(r["steps"][1]["depends_on"], ["lift"])
        with self.assertRaisesRegex(ValueError, "Sheet overlaps"):
            e.solve([dict(step, faces=[1])])
        with self.assertRaisesRegex(ValueError, "support"):
            e.solve([dict(step, axis=[1, 0, 0])])

    def test_legacy_brush_parity(self):
        c = strip()
        conf = config(part="face", masks=[dict(samples=[[1, .4]])], fixed=["end"])
        controls = [dict(id="g", kind="grab", seeds=[1], delta_mm=[0., .1, 0.], radius_mm=1.7),
                    dict(id="move", kind="follow", region="pair", delta_mm=[0., .05, 0.], fade_mm=1.)]
        with self.assertRaisesRegex(ValueError, "Rigid follow"):
            Engine(c, conf).solve(controls)
        conf["masks"][0]["samples"] = [[2, .4]]
        controls[0]["seeds"] = [2]
        d, allowed, plan = Engine(c, conf).solve([dict(id="both", kind="brush", controls=controls)])
        conf.pop("part")
        expected, domain, old = solve(c, dict(conf, controls=controls, target="test", max_mm=2.))
        np.testing.assert_allclose(d, expected, atol=1e-14)
        np.testing.assert_equal(allowed, domain)
        for key in ("covered", "fixed_inside", "allowed", "overlap", "split", "follow_core"):
            self.assertEqual(plan[key], old[key])
        np.testing.assert_equal(d[[0, 4]], 0.)

    def test_defaults_are_scaled_and_anchored(self):
        c = strip()
        c.p *= 3
        engine = Engine(c, config(part="eye"))
        grab = dict(id="g", kind="grab", seeds=[3], delta_mm=[0., .1, 0.])
        default, _, r = engine.solve([grab])
        manual, _, _ = engine.solve([dict(grab, radius_mm=9.)])
        np.testing.assert_equal(default, manual)
        self.assertEqual(r["max_mm"], 3.)
        delta, _, _ = engine.solve([dict(id="s", kind="slide", edges=[[1, 2]], factor=.1),
                                    dict(id="r", kind="relax", region="pair", factor=.05)])
        self.assertTrue(delta.any())

    def test_invalid_input_and_protection(self):
        c = strip(hidden=np.arange(10)==3, native_mask=np.array([0., 0., .5]+[0.]*7))
        e = Engine(c, config(fixed=["end"]))
        bad = [exact("x", i, [.01, 0., 0.]) for i in (0, 2, 3, 4)]
        bad.extend([dict(id="x", kind="smooth", path=path) for path in ([0, 2, 3], [0, 1, 0], [1, 3, 2])])
        bad += [dict(id="x", kind="smooth", path=[2, 3, 4]),
                exact("x", 1, [.7, 0., 0.]), exact("x", 1, [float("inf"), 0., 0.])]
        for step in bad:
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "detail / x"):
                e.solve([step])
        masked, _, r = e.solve([dict(id="g", kind="grab", seeds=[2], delta_mm=[0., .1, 0.], radius_mm=0.)])
        self.assertAlmostEqual(masked[2, 1], .05)
        self.assertEqual(r["fixed_inside"], [0, 3, 4])
        self.assertEqual(r["masked"], 1)

    def test_step_rejects_inversion_even_if_later_step_would_restore(self):
        c = mesh([[0., 0., 0.], [2., 0., 0.], [1., .1, 0.]], [[0, 1, 2]])
        e = Engine(c, {"regions": {"top": {"ids": [2]}}, "allow": "top"})
        with self.assertRaisesRegex(ValueError, "overturned"):
            e.solve([exact("flip", 2, [0., -.2, 0.]), exact("undo", 2, [0., .2, 0.])])


if __name__ == "__main__":
    unittest.main()
