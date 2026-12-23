"""Standalone synthetic tests. Run with the bundled interpreter and -B."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "tools/agent_sculpt_batch").is_dir())
sys.path.insert(0, str(ROOT / "tools"))
from agent_sculpt_batch.mesh import Cage
if (HERE / "edges.py").is_file():  # isolated prototype
    sys.path.insert(0, str(HERE))
    from edges import Engine
else:
    from sculpt_studio.edges import Engine


def layers(**kwargs):
    # Two separate upright grids with matching rows. Pair i with i+15.
    xyz = [[x, y, z] for y in (0., .1) for z in (0., 1., 2.) for x in range(-2, 3)]
    faces = [[i, i+1, i+6, i+5] for start in (0, 15) for i in range(start, start+10) if i%5 != 4]
    edges = sorted({tuple(sorted(pair)) for row in faces for pair in zip(row, row[1:]+row[:1])})
    return Cage(xyz, edges, sum(faces, []), np.arange(0, 4*len(faces), 4), **kwargs)


def config(**kwargs):
    selections = {"all": range(30), "base": range(15), "other": range(15, 30),
                  "mid": range(5, 10), "core": [6, 7], "partial": [7, 8],
                  "edge": [0, 4], "isolated": [14], "lock": [7], "tip": [22]}
    return dict(allow="all", regions={k: dict(ids=list(v)) for k,v in selections.items()}, **kwargs)


def field(**kwargs):
    return dict(id="profile", kind="field", region="base", **kwargs)


def move(i, delta=.05, label="move"):
    return dict(id=label, kind="exact", deltas=[[i, [0., delta, 0.]]])


def transfer(**kwargs):
    return dict(id="layer", kind="transfer", source="base", region="other", **kwargs)


class Fields(unittest.TestCase):
    def setUp(self):
        self.c = layers()
        self.engine = Engine(self.c, config())

    def test_profile_falloff_and_protection(self):
        hidden = np.arange(30) == 8
        c = layers(hidden=hidden, native_mask=(np.arange(30)==6)*.25)
        e = Engine(c, config(fixed=["edge"], masks=[dict(samples=[[11, 1.]])]))
        s = field(knots=[[0,[0,0,0]], [2,[0,.2,0]]], center_mm=[0,0,1], radius_mm=[2,1,3])
        d, _, r = e.solve([s])
        np.testing.assert_allclose(d[5:10, 1], [0, .0375, .1, 0, 0])
        np.testing.assert_equal(d[[0,4,8,11]], 0)
        np.testing.assert_equal(d[15:], 0)
        self.assertEqual(r["fixed_inside"], [0,4,8,11])
        self.assertEqual(r["masked"], 1)
        json.dumps(r, allow_nan=False)

    def test_smooth_profile_clamping_and_axial_bounds(self):
        s = field(knots=[[.5,[0,0,0]], [2.5,[0,.2,0]]], curve="smooth")
        d, _, _ = self.engine.solve([s])
        np.testing.assert_allclose(d[[2,7,12], 1], [0, .03125, .16875])
        s = field(knots=[[0,[0,.2,0]]], bounds_mm=[.5,2], fade_mm=1.)
        d, _, r = self.engine.solve([s])
        np.testing.assert_allclose(d[[2,7,12], 1], [0, .1, 0])
        self.assertEqual(r["covered"], list(range(5, 10)))
        d, _, _ = self.engine.solve([dict(s, fade_mm=0.)])
        np.testing.assert_allclose(d[[2,7,12], 1], [0,.2,.2])

    def test_lateral_cap_scale_and_side_profiles(self):
        s = field(origin_mm=[0,-1,0], scale=[[0,[.9,1.1]]], cap_mm=1.,
                  positive=[[0,[0,0,.05]]], negative=[[0,[0,0,-.1]]], blend_mm=2.)
        d, _, _ = self.engine.solve([s])
        np.testing.assert_allclose(d[5:10, 0], [.1, .0875, 0, -.0875, -.1], atol=1e-13)
        np.testing.assert_allclose(d[5:10, 1], .1)
        np.testing.assert_allclose(d[5:10, 2], [-.1, -.05, 0, .025, .05])

    def test_local_frame_and_rotated_ellipsoid(self):
        s = field(axis=[3,0,0], lateral=[1,0,2], origin_mm=[0,0,1],
                  scale=[[0,[1.1,1.]]], radius_mm=[2,1,1])
        d, _, r = self.engine.solve([s])
        np.testing.assert_allclose(d[[2,7,12], 2], [-.05,0,.05])
        np.testing.assert_equal(d[:, :2], 0.)
        self.assertEqual(r["covered"], [2,7,12])

    def test_default_radius_and_blend_use_local_edge(self):
        s = field(positive=[[1,[.05,0,0]]], center_mm=[0,0,1])
        e = Engine(self.c, config(part="eye"))
        default = e.solve([s])[0]
        explicit = e.solve([dict(s, radius_mm=3., blend_mm=1.)])[0]
        np.testing.assert_equal(default, explicit)
        self.assertGreater(default[9,0], 0.)

    def test_smooth_displacements_no_leak(self):
        e = Engine(self.c, config(fixed=["lock"]))
        s = field(knots=[[0,[0,0,0]], [1,[0,.1,0]], [2,[0,0,0]]], smooth_iterations=1)
        d, _, _ = e.solve([s])
        np.testing.assert_equal(d[[2,7,12]], 0.)
        np.testing.assert_equal(d[15:], 0.)
        self.assertAlmostEqual(d[1,1], .025/3)
        self.assertAlmostEqual(d[6,1], .1-.05/3)
        single = dict(s, region="isolated", knots=[[0,[0,.1,0]]])
        self.assertAlmostEqual(e.solve([single])[0][14,1], .1)

    def test_rigid_protection_conflict_and_follow(self):
        s = field(scale=[[0,[.9,1.]]], rigid=["core"])
        follow = dict(id="extra", kind="follow", region="core", delta_mm=[0,0,.02], fade_mm=0.)
        d, _, r = self.engine.solve([s, follow])
        np.testing.assert_allclose(d[[6,7]], [[.05,0,.02]]*2)
        self.assertEqual(r["follow_core"], [6,7])
        for steps in [[s,move(6)], [move(7),s]]:
            with self.assertRaisesRegex(ValueError, "Rigid group distorted.*core.*6 and 7"):
                self.engine.solve(steps)
        with self.assertRaisesRegex(ValueError, "partial point 7 overlaps"):
            self.engine.solve([dict(s, rigid=["core","partial"])])
        for params in [dict(fixed=["lock"]), dict(masks=[dict(samples=[[7,.2]])])]:
            with self.assertRaisesRegex(ValueError, "core point 7 protected"):
                Engine(self.c, config(**params)).solve([s])
        with self.assertRaisesRegex(ValueError, "core point 6 protected or outside"):
            self.engine.solve([dict(s, center_mm=[0,0,1], radius_mm=.8)])

    def test_transfer_matches_pairs_uses_batch_start_and_is_idempotent(self):
        s = field(knots=[[0,[0,.04,0]], [2,[0,.12,0]]])
        b = transfer()
        pairs = dict(kind="transfer", id="pairs", pairs=[[i,i+15] for i in reversed(range(15))])
        d, _, r = self.engine.solve([s,b,pairs])
        np.testing.assert_allclose(d[:15], d[15:])
        self.assertEqual(r["steps"][2]["moved"], 0)
        self.assertEqual(r["steps"][1]["depends_on"], ["profile"])
        self.assertEqual(r["steps"][1]["paired"], 15)
        self.assertAlmostEqual(r["steps"][1]["max_gap_mm"], .1)
        np.testing.assert_allclose(self.engine.solve([s,pairs])[0], d)
        # Move the layer beyond the distance where its nearest support would
        # switch if evaluated on the live shape rather than the batch origin.
        shift = field(knots=[[0,[.55,0,0]]])
        d, _, _ = self.engine.solve([shift, move(7,.01), b])
        self.assertAlmostEqual(d[22,1], .01)
        self.assertAlmostEqual(d[21,1], 0.)
        json.dumps(r, allow_nan=False)

    def test_transfer_rejects_ambiguity_conflicts_and_protection(self):
        pair = dict(kind="transfer", id="pair", pairs=[[7,22]])
        for step, reason in [
            (dict(pair, pairs=[[6,22],[7,22]]), "Duplicate transfer target 22"),
            (dict(pair, pairs=[[6,22],[22,8]]), "Overlapping transfer groups at 22"),
            (dict(pair, max_gap_mm=.05), "7 to 22 gap"),
            (transfer(max_gap_mm=.05), "0 to 15 gap"),
        ]:
            with self.assertRaisesRegex(ValueError, reason):
                self.engine.solve([move(7),step])
        with self.assertRaisesRegex(ValueError, "No source displacement"):
            self.engine.solve([pair])
        with self.assertRaisesRegex(ValueError, "Transfer 7 to 22 conflicts"):
            self.engine.solve([move(7),move(22,.02,"pre"),pair])
        d, _, r = self.engine.solve([move(7),move(22,.02,"pre"),dict(pair,replace=True)])
        self.assertAlmostEqual(d[22,1], .05)
        self.assertEqual(r["steps"][-1]["replaced"], 1)
        for params in [dict(fixed=["tip"]), dict(masks=[dict(samples=[[22,.2]])])]:
            with self.assertRaisesRegex(ValueError, "Protected transfer target 22"):
                Engine(self.c, config(**params)).solve([move(7),pair])
        c = layers()
        c.p[22,0] = .5
        with self.assertRaisesRegex(ValueError, "Ambiguous source at target 22"):
            Engine(c, config()).solve([move(7),transfer()])

    def test_replacement_recomputes_even_inactive_read_and_keeps_independent(self):
        # Point 14 starts outside the ellipse. An upstream edit moves it inside.
        s = field(knots=[[0,[0,.1,0]]], center_mm=[0,0,2], radius_mm=2.)
        b = transfer()
        independent = move(0,.02,"stable")
        change = dict(id="tip", kind="exact", deltas=[[14,[-.15,0,0]]])
        before, _, _ = self.engine.solve([independent,s,b])
        self.assertEqual(before[14,1], 0.)
        steps = [independent,change,s,b]
        d, _, r = self.engine.solve(steps)
        self.assertEqual([x["cached"] for x in r["steps"]], [True,False,False,False])
        self.assertGreater(d[14,1], 0.)
        self.assertAlmostEqual(d[14,1], d[29,1])
        np.testing.assert_equal(d, Engine(self.c,config()).solve(steps)[0])
        self.assertTrue(all(x["cached"] for x in self.engine.solve(steps)[2]["steps"]))
        with self.assertRaisesRegex(ValueError, "profile: Step displacement.*point 12"):
            self.engine.solve([independent,change,dict(s,max_mm=.02),b])
        self.assertTrue(all(x["cached"] for x in self.engine.solve(steps)[2]["steps"]))
        np.testing.assert_equal(before, self.engine.solve([independent,s,b])[0])
        np.testing.assert_equal(self.engine.solve([])[0], 0.)
        np.testing.assert_equal(self.c.p, layers().p)

    def test_invalid_field_parameters(self):
        s = field(knots=[[0,[.1,0,0]]])
        for params in [dict(curve="none"), dict(blend_mm=2), dict(cap_mm=1), dict(fade_mm=1),
                       dict(axis=[1,0,0], lateral=[1,0,0]), dict(radius_mm=[1,0,2]),
                       dict(bounds_mm=[0,0]), dict(scale=[[0,[1,-1]]]),
                       dict(smooth_iterations=True), dict(knots=s["knots"]*2), dict(knots=[]),
                       dict(knots=[[0,[0,0,0]]]), dict(positive=[[1,[1,float("inf"),0]]])]:
            with self.subTest(params=params), self.assertRaisesRegex(ValueError, "detail / profile"):
                self.engine.solve([dict(s, **params)])


if __name__ == "__main__":
    unittest.main()
