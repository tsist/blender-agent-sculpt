"""Query summaries and depth proposals are advisory. No Blender writes."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"skills/blender-agent-sculpt/scripts"))
from sculpt_paths import Paths
from sheet_plan import plan_inputs
from seat_fit import fit_sheet


def sample():
    coords = [[0,0,0],[4,0,0],[4,0,4],[0,0,4],
              [1,-2,1],[3,-2,1],[3,-2,3],[1,-2,3],
              [0,.5,0],[4,.5,0],[4,.5,4],[0,.5,4]]
    faces = [[slot,slot,0,list(range(k,k+4))] for slot,k in enumerate([0,4,8])]
    vertices = [[i,*q,0.,0.,0.,0.,False,[i//4*4+(i+1)%4, i//4*4+(i-1)%4]] for i,q in enumerate(coords)]
    return Paths(dict(detail=dict(vertices=vertices, faces=faces),
        snapshot=dict(identity=dict(vertices=12,faces=3,hashes=dict(position='x'),name='fixture',risks=[]),
                      materials=['support','sheet','behind'],visible=True,modifiers=[
                          dict(name='sub',type='SUBSURF',viewport=True),dict(name='mask',type='MASK',viewport=True)])))


class HelperTest(unittest.TestCase):
    def test_inventory(self):
        m = sample()
        rows = m.summary()
        self.assertEqual([x["free_edges"] for x in rows], [4,4,4])
        self.assertEqual(rows[1]['bounds_mm'], [[1.,-2.,1.],[3.,-2.,3.]])
        self.assertEqual(rows[1]['sizes'], [4])
        self.assertEqual(rows[1]['neighbors'], [])
        self.assertEqual(len(m.incident), 12)

    def test_endpoints(self):
        m = sample()
        state = dict(object='fixture',good={'file':'test.blend'})
        spec = plan_inputs(m,state,1,0,6.)
        self.assertEqual(spec["sheet"], 1)
        self.assertEqual(spec["materials"], {"1":"sheet","0":"support"})
        self.assertEqual(spec["ids"], [4,5,6,7])
        with self.assertRaises(ValueError):
            plan_inputs(m,state,1,1,6.)
        m.query["snapshot"]["modifiers"][-1]["viewport"]=False
        with self.assertRaises(ValueError):
            plan_inputs(m,state,1,0,6.)

    def test_distinct_sheet_and_support(self):
        m = sample()
        for bad in [dict(sheet_ids=[4,5,6]),dict(support_face_ids=[0,2]),dict(support_face_ids=[1]),
                    dict(gap_mm=0.),dict(gap_mm=float("nan")),dict(axis=[1,-1,0]),
                    dict(axis=[0,1,0]),dict(support_mm={4:1}),dict(sheet_mm={i:1. for i in range(4,8)})]:
            params = dict(paths=m,sheet_ids=m.ids(1),support_face_ids=[0],axis=[0,-1,0],gap_mm=.5)
            with self.subTest(options=bad), self.assertRaises(ValueError):
                fit_sheet(**dict(params,**bad))

    def test_fixed_axes(self):
        m = sample()
        orig = m.p.copy()
        step,s = fit_sheet(m,m.ids(1),[0],axis=[0,-1,0],gap_mm=.5)
        self.assertEqual(step["deltas"],[[i,[0.,1.5,0.]] for i in range(4,8)])
        self.assertEqual(s['predicted_mm'],[.5,.5,.5])
        self.assertTrue(np.array_equal(orig,m.p))

    def test_measured_variation_limited(self):
        m=sample()
        step,s=fit_sheet(m,m.ids(1),[0],axis=[0,-1,0],gap_mm=.5,
                  support_mm={4:0.,5:0.,6:.18,7:-.1},sheet_mm=dict.fromkeys(m.ids(1),2.),max_slope=.01)
        self.assertLessEqual(s['parts'][0]['max_slope'],.01000001)
        self.assertAlmostEqual(s["predicted_mm"][1],.5)
        self.assertTrue(all(d[0]==d[2]==0 for _,d in step["deltas"]))
