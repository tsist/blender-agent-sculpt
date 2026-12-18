"""Numerical tests for the public cage semantics, runnable with Blender's Python."""
from copy import deepcopy
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from agent_sculpt_batch.mesh import Cage, Regions
from agent_sculpt_batch.solver import solve


def sheets(**kwargs):
    """Two identical unconnected quad grids, with only 0.1 mm separating them."""
    xyz = [[x, y, z] for z in (0., .1) for y in range(5) for x in range(5)]
    quads = [[i, i+1, i+6, i+5] for i in range(50) if i % 5 < 4 and i % 25 < 20]
    edges = sorted({tuple(sorted(e)) for f in quads for e in zip(f, f[1:] + f[:1])})
    attr = dict(face_set=np.array([1, 1, 2, 2]*8), slots=["lower", "upper"],
                material=np.repeat([0, 1], 16), selected=np.arange(50) == 12)
    return Cage(xyz, edges, np.ravel(quads), np.arange(0, 128, 4), attributes=attr, **kwargs)


def grab(key="g", seed=12, v=(.15, 0., 0.), reach=3.):
    return dict(id=key, kind="grab", seeds=[seed], delta_mm=list(v), radius_mm=reach)


def recipe(*controls):
    regions = dict(both=dict(box_mm=[[-1,-1,-1],[5,5,1]]), lower=dict(material="lower"),
                   center=dict(ids=[12]), edge=dict(ids=[10]), row=dict(ids=[10,11,12,13,14]))
    return dict(target="example", regions=regions, allow="both", max_mm=2, controls=list(controls))


class TestRegions(unittest.TestCase):
    def setUp(self):
        self.c = sheets()

    def test_geometry(self):
        np.testing.assert_allclose(self.c.normals, np.tile([0,0,1], (50,1)))
        self.assertEqual(sorted(self.c.adjacent(12)), [7,11,13,17])
        self.assertEqual(len(self.c.e),80)

    def test_regions_order_not_significant(self):
        r = Regions(self.c, {"union":{"union":["rim","point"]}, "point":{"selected":True},
                             "rim":{"difference":["all","point"]}, "all":{"material":"lower"}})
        np.testing.assert_array_equal(r["union"], r["all"])
        self.assertTrue(r["point"][12])
        self.assertEqual(r["rim"].sum(),24)

    def test_sets_and_shared_boundary(self):
        r = Regions(self.c, {"a":{"face_set":1},"b":{"face_set":1,"boundary":"inside"},
                             "one":{"faces":[0]},"side":{"material":"lower"},
                             "subset":{"intersect":["b","side"]}})
        self.assertTrue(r["a"][12])
        self.assertFalse(r["b"][12])
        self.assertEqual(r["subset"].sum(),10)
        self.assertEqual(r.summary()["one"]["ids"], [0,1,5,6])

    def test_limited_growth(self):
        r = Regions(self.c, {"row":{"ids":[10,11,12,13,14]}, "p":{"ids":[12]},
                             "g":{"grow":"p","metric":"rings","rings":1,"within":"row"}})
        self.assertEqual(r.summary()["g"]["ids"],[11,12,13])

    def test_regions_fail_closed(self):
        for case in [{"a":{"ids":[]}},{"a":{"ids":[2,2]}},{"a":{"ids":[-1]}},
                     {"a":{"ids":[True]}},{"a":{"ids":[50]}},{"a":{"material":"missing"}},
                     {"a":{"group":"missing"}},{"a":{"grow":"a","rings":1}},
                     {"a":{"faces":[32]}},{"a":{"union":["b","c"]}},
                     {"a":{"face_set":1,"typo":True}},{"a":{"mask_min":0}},
                     {"a":{"box_mm":[[1,1,1],[0,0,0]]}}, {"a":{"selected":False}}]:
            with self.subTest(case=case), self.assertRaises(ValueError):
                Regions(self.c,case)


class TestGrabs(unittest.TestCase):
    def setUp(self):
        self.c = sheets()

    def test_thin_and_sphere(self):
        s = grab()
        for metric, expected in [("surface",False),("sphere",True)]:
            d, _, report = solve(self.c,recipe(dict(s,metric=metric)))
            self.assertEqual(bool(d[37,0]), expected)
            self.assertIn(12,report["covered"])

    def test_zero_radius_and_rings(self):
        _, _, r = solve(self.c,recipe(grab(reach=0)))
        self.assertEqual(r["covered"],[12])
        g = grab()
        g.pop("radius_mm")
        d, _, r = solve(self.c,recipe(dict(g,metric="rings",rings=1)))
        self.assertEqual(r["covered"], [7,11,12,13,17])
        self.assertAlmostEqual(d[7,0],.075)

    def test_immutable_input(self):
        p = self.c.p.copy()
        m = recipe(grab())
        original = deepcopy(m)
        solve(self.c,m)
        self.assertEqual(m,original)
        np.testing.assert_array_equal(p,self.c.p)

    def test_curve_and_strength(self):
        for curve,value in [("smooth",.5),("linear",.5),("cosine",.5),("sharp",.25),("flat",1.)]:
            g=dict(grab(reach=2),falloff=curve,strength=.4)
            d,_,_=solve(self.c,recipe(g))
            self.assertAlmostEqual(d[11,0],value*.4*.15)

    def test_native_mask_hidden_and_soft(self):
        mask=np.zeros(50)
        mask[7],mask[13]=1,.25
        c=sheets(native_mask=mask,hidden=np.arange(50)==11)
        d,allowed,report=solve(c,dict(recipe(grab()),masks=[{"region":"row","value":.1}]))
        self.assertFalse(allowed[7] or allowed[11])
        self.assertEqual(set(report["fixed_inside"]), {7,11})
        self.assertEqual(d[7,0],0)
        self.assertEqual(d[11,0],0)
        self.assertAlmostEqual(d[13,0],.75*.15*20/27)
        self.assertAlmostEqual(d[12,0],.9*.15)

    def test_mask_fade(self):
        m=dict(recipe(dict(grab(reach=5),falloff="flat")),
               masks=[{"region":"edge","value":1,"fade_mm":2}])
        d,_,_=solve(self.c,m)
        np.testing.assert_allclose(d[[10,11,12],0],[0,.075,.15])

    def test_sparse_samples_and_trace(self):
        q=recipe(grab(reach=3))
        q.update(masks=[{"samples":[[12,.6],[11,1.]]}],trace=[11,12,38])
        d,_,r=solve(self.c,q)
        self.assertEqual(d[11,0],0.)
        self.assertAlmostEqual(d[12,0],.06)
        self.assertTrue(r["trace"]["12"]["inputs"][0]["anchor"])
        self.assertEqual(r["trace"]["38"]["inputs"],[])
        for samples in ([[7,.5],[7,.5]],[[False,.9]],[[13,1.1]],[[0]],[[87,.5]]):
            with self.assertRaises(ValueError):
                solve(self.c,dict(q,masks=[{"samples":samples}]))

    def test_fixed_barrier(self):
        spec=recipe(grab(seed=11,reach=10))
        spec.update(allow="row",fixed=["center"])
        d,_,r=solve(self.c,spec)
        self.assertEqual(r["covered"],[10,11])
        self.assertEqual(d[13,0],0)

    def test_direction(self):
        m=np.array([[0.,-20.,0.],[10.,0.,0.],[0.,0.,30.]])
        d=solve(sheets(matrix=m),recipe(dict(grab(),direction="local")))[0]
        np.testing.assert_allclose(d[12],[0,.15,0])
        for mode in ("normal","mean_normal","tangent"):
            g=grab()
            del g["delta_mm"]
            g.update(direction=mode,distance_mm=-.2)
            if mode=="tangent":
                g.update(axis=[0,4,6])
            d=solve(self.c,recipe(g))[0]
            expected=[0,-.2,0] if mode=="tangent" else [0,0,-.2]
            np.testing.assert_allclose(d[12],expected)

    def test_invalid_controls(self):
        g=grab()
        for change in [dict(seeds=[]),dict(delta_mm=[0,0,0]),dict(seeds=[-1]),dict(seeds=[True]),
                       dict(delta_mm=[float("nan"),0,0]),dict(strength=True),dict(radius_mm=-1),
                       dict(metric="nonsense"),dict(typo="error"),dict(falloff="nonsense"),
                       dict(rings=1),dict(direction="normal"),dict(direction="tangent"),
                       dict(seed_region="row"),dict(kind="something"),dict(strength=0)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                solve(self.c,recipe(dict(g,**change)))

    def test_domain_violation(self):
        for spec in [dict(recipe(grab()),fixed=["center"]),dict(recipe(grab()),allow="edge"),
                     dict(recipe(grab()),fixed=["both"]),recipe(grab(),grab())]:
            with self.assertRaises(ValueError):
                solve(self.c,spec)


class TestCoordination(unittest.TestCase):
    def setUp(self):
        self.c=sheets()

    def test_shared_target_does_not_stack(self):
        d1=solve(self.c,recipe(grab()))[0]
        pair=recipe(grab(),grab("duplicate"))
        d2=solve(self.c,pair)[0]
        np.testing.assert_allclose(d1,d2,rtol=1e-14,atol=1e-14)
        explicit=solve(self.c,dict(pair,mix="add"))[0]
        np.testing.assert_allclose(explicit,d1*2)

    def test_split_and_order(self):
        controls=[grab("left",11,[.2,0,0]),grab("right",13,[-.2,0,0]),grab("top",7,[0,0,.05])]
        d,_,p=solve(self.c,recipe(*controls))
        reverse=solve(self.c,recipe(*reversed(controls)))[0]
        np.testing.assert_array_equal(d,reverse)
        self.assertIn(12,p["split"])
        self.assertTrue(d[11,0] > 0 and d[13,0] < 0)
        self.assertAlmostEqual(d[12,0],0)
        with self.assertRaisesRegex(ValueError,"Opposite"):
            solve(self.c,dict(recipe(*controls),conflict="reject"))

    def test_exact_incompatible_controls(self):
        with self.assertRaisesRegex(ValueError,"Contradictory"):
            solve(self.c,recipe(grab("a"),grab("b",12,[-.1,0,0])))

    def test_rigid_follow(self):
        f=dict(id="orbit",kind="follow",region="row",delta_mm=[0,.4,0],fade_mm=2)
        d,_,report=solve(self.c,recipe(f,grab()))
        self.assertEqual(report["follow_core"],[10,11,12,13,14])
        np.testing.assert_allclose(d[10:15],np.tile([0,.4,0],(5,1)))
        self.assertAlmostEqual(d[7,1],.2)
        self.assertFalse(d[25:].any())
        for m in [dict(recipe(f),fixed=["edge"]),recipe(f,dict(f,id="second")),
                  dict(recipe(f),masks=[dict(region="center",value=.1)])]:
            with self.assertRaises(ValueError):
                solve(self.c,m)

    def test_overlap_follow_and_brush(self):
        f=dict(id="orbit",kind="follow",region="center",delta_mm=[-.2,0,0],fade_mm=2.)
        for extra in ({}, {"conflict":"reject"}, {"mix":"add"}):
            with self.assertRaisesRegex(ValueError,"(Opposite|Contradictory)"):
                solve(self.c,dict(recipe(f,grab()),**extra))
        with self.assertRaisesRegex(ValueError,"overridden by rigid"):
            solve(self.c,recipe(f,grab(reach=0,v=[-.2,0,0])))
        d,_,r=solve(self.c,recipe(f,grab(seed=11)))
        self.assertIn(12,r["split"])
        self.assertAlmostEqual(d[12,0],-.2)
        self.assertEqual(r["controls"][0]["overridden_by_rigid"],1)
        self.assertTrue(all(x["opposed"] for x in r["controls"]))

    def test_opposing_follow_halos(self):
        a=dict(id="a",kind="follow",region="center",delta_mm=[-.2,0,0],fade_mm=2.)
        b=dict(a,id="b",region="edge",delta_mm=[.2,0,0])
        with self.assertRaisesRegex(ValueError,"Opposite"):
            solve(self.c,dict(recipe(a,b),conflict="reject"))
        d,_,r=solve(self.c,recipe(a,b))
        self.assertIn(11,r["split"])
        self.assertAlmostEqual(d[11,0],0)

    def test_explicit_sum_survives_opposed_halo(self):
        f=dict(id="orbit",kind="follow",region="center",delta_mm=[-.1,0,0],fade_mm=1.0001)
        a,b=grab("A",11,[.1,0,0],0),grab("B",11,[.1,0,0],0)
        d,_,r=solve(self.c,dict(recipe(a,b,f),mix="add"))
        self.assertAlmostEqual(d[11,0],.2)
        self.assertIn(11,r["split"])
        self.assertEqual([x["opposed"] for x in r["controls"]],[1,1,1])

    def test_rounded_weight_does_not_change_core(self):
        self.c.p[11]=self.c.p[12]+[.0001,0,0]
        f=dict(id="orbit",kind="follow",region="center",delta_mm=[.2,0,0],fade_mm=1e6)
        d,_,r=solve(self.c,dict(recipe(f),masks=[{"samples":[[11,.5]]}]))
        self.assertEqual(r["follow_core"],[12])
        self.assertAlmostEqual(d[11,0],.1)

    def test_opposite_flat_tops(self):
        a=dict(grab("left",11,[.2,0,0]),falloff="flat")
        b=dict(grab("right",13,[-.2,0,0]),falloff="flat")
        d,_,r=solve(self.c,recipe(a,b))
        self.assertIn(12,r["split"])
        np.testing.assert_allclose(d[[11,12,13],0],[.2,0.,-.2],atol=1e-12)

    def test_omit(self):
        r=recipe(grab("a",7),grab("b"))
        d=solve(self.c,r,omit=["a"])[0]
        np.testing.assert_array_equal(d,solve(self.c,recipe(grab("b")))[0])
        self.assertFalse(solve(self.c,r,omit=["a","b"])[0].any())
        with self.assertRaises(ValueError):
            solve(self.c,r,omit=["missing"])

    def test_directed_slide(self):
        g=dict(kind="slide",id="s",edges=[[12,13]],factor=.25)
        d=solve(self.c,recipe(g))[0]
        np.testing.assert_array_equal(d[12],[.25,0,0])
        for change in [dict(edges=[[12,14]]),dict(edges=[[12,13],[12,11]]),
                       dict(edges=[[12,12]]),dict(factor=1.)]:
            with self.assertRaises(ValueError):
                solve(self.c,recipe(dict(g,**change)))

    def test_tangent_relax(self):
        self.c.p[12,0] += .4
        g=dict(kind="relax",id="r",region="center",factor=.5)
        d=solve(self.c,recipe(g))[0]
        np.testing.assert_allclose(d[12],[-.2,0.,0.])

    def test_stationary_relax_does_not_weaken_grab(self):
        g=dict(kind="relax",id="r",region="lower",factor=.1)
        d=solve(self.c,recipe(grab(reach=0),g))[0]
        np.testing.assert_allclose(d[12],[.15,0,0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
