"""Regression checks for Blender-local paired edits, with no dependency on bpy."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from agent_sculpt_batch.mesh import Cage
from agent_sculpt_batch.solver import solve
from agent_sculpt_batch.symmetry import partners, validate
from sculpt_studio.edges import Engine


def mesh(xyz, faces, matrix=None):
    rot = np.eye(3) if matrix is None else matrix
    edges = {tuple(sorted(e)) for f in faces for e in zip(f, f[1:]+f[:1])}
    local = np.asarray(xyz, float)
    return Cage(local @ rot.T + [17, 23, 31], sorted(edges), sum(faces, []),
                np.cumsum([0]+list(map(len, faces[:-1]))), matrix=rot,
                attributes=dict(local_mm=local))


def grid(matrix=None):
    return mesh([[x,y,0] for y in (-1,0,1) for x in (-1,0,1)],
                [[i,i+1,i+4,i+3] for i in (0,1,3,4)], matrix)


def job(**changes):
    base = dict(regions=dict(all=dict(ids=list(range(9))), left=dict(ids=[3]),
                             core=dict(ids=[3,4])), allow="all", max_mm=1)
    base.update(changes)
    return base


def exact(i=3, dx=.05):
    return dict(id="a",kind="exact",deltas=[[i,[dx,0,.02]]])


class Symmetry(unittest.TestCase):
    def test_batch_and_studio_defaults_in_local_space(self):
        c=grid(np.array([[0,-2,0],[1,0,0],[0,0,1]]))
        control=dict(id="a",kind="grab",seeds=[3],radius_mm=0,delta_mm=[.04,.05,.02])
        a=solve(c,dict(job(),target="t",controls=[control]))[0]
        b=Engine(c,job()).solve([control])[0]
        np.testing.assert_allclose(a,b,atol=1e-12)
        np.testing.assert_allclose(a[5],[.04,-.05,.02])
        self.assertEqual(validate(c,a)["paired"],1)
        a[5]=0
        with self.assertRaises(ValueError): validate(c,a)

    def test_center_and_contradictions(self):
        e=Engine(grid(),job())
        d=e.solve([exact(4)])[0]
        np.testing.assert_allclose(d[4],[0,0,.02])
        for other in ([0,0,0],[.05,0,.02]):
            with self.assertRaisesRegex(ValueError,"mirror"):
                e.solve([dict(exact(),deltas=exact()["deltas"]+[[5,other]])])

    def test_two_targets_do_not_double(self):
        d=Engine(grid(),job()).solve([dict(exact(),deltas=exact()["deltas"]+[[5,[-.05,0,.02]]])])[0]
        np.testing.assert_allclose(d[5],[-.05,0,.02])

    def test_protected_partner(self):
        for j in (job(allow="left"),job(fixed=["left"]),job(masks=[dict(samples=[[5,.5]])])):
            with self.assertRaises(ValueError): Engine(grid(),j).solve([exact()])
        c=grid()
        c.hidden[5]=True
        with self.assertRaisesRegex(ValueError,"mirror"): Engine(c,job()).solve([exact()])

    def test_opt_out_and_invalid_setting(self):
        d=Engine(grid(),job(symmetry_x=False)).solve([exact()])[0]
        np.testing.assert_array_equal(d[5],[0,0,0])
        with self.assertRaises(ValueError): Engine(grid(),job(symmetry_x=1))

    def test_rigid_center_conflict(self):
        follow=dict(id="a",kind="follow",region="core",fade_mm=0,delta_mm=[.03,0,0])
        with self.assertRaisesRegex(ValueError,"rigid"):
            solve(grid(),dict(job(),target="t",controls=[follow]))

    def test_rigid_center_cannot_silently_lose_one_component(self):
        cfg = job()
        cfg["regions"]["line"] = {"ids": [1,4,7]}
        follow = dict(id="shift", kind="follow", region="line",
                      fade_mm=0, delta_mm=[.03,0,.02])
        e = Engine(grid(),cfg)
        for bad in (follow, dict(id="combo",kind="brush",controls=[follow]),
                    dict(id="field",kind="field",region="line",rigid=["line"],
                         knots=[[0,[.03,0,.02]]])):
            with self.assertRaisesRegex(ValueError, "rigid translation"):
                e.solve([bad])
        with self.assertRaisesRegex(ValueError, "rigid translation"):
            solve(grid(),dict(cfg,target="t",controls=[follow]))
        good = dict(follow,delta_mm=[0,0,.02])
        for d in (e.solve([good])[0],solve(grid(),dict(cfg,target="t",controls=[good]))[0]):
            np.testing.assert_allclose(d[[1,4,7]],[[0,0,.02]]*3)
        d = Engine(grid(),dict(cfg,symmetry_x=False)).solve([follow])[0]
        np.testing.assert_allclose(d[[1,4,7]],[[.03,0,.02]]*3)

    def test_mirror_does_not_edit_transfer_source(self):
        with self.assertRaisesRegex(ValueError,"mirror"):
            Engine(grid(),job()).solve([exact(),dict(kind="transfer",id="b",pairs=[[3,5]],replace=True)])

    def test_wrong_edge_and_ambiguous_coincidence(self):
        c=mesh([[-1,0,0],[-1,1,0],[-1,1,1],[-1,0,1],[1,0,0],[1,1,1],[1,0,1],[1,-1,1]],
               [[0,1,2,3],[4,7,6,5]])
        self.assertEqual(partners(c)[0],-1)
        c=grid()
        c.attrs["local_mm"][8]=c.attrs["local_mm"][5]
        self.assertNotEqual(partners(c)[3],8)

    def test_previous_mirrored_write_invalidates_cache(self):
        e=Engine(grid(),job())
        b=dict(exact(5),id="b")
        e.solve([exact(),b])
        d,_,plan=e.solve([exact(dx=.01),b])
        self.assertFalse(plan["steps"][1]["cached"])
        self.assertEqual(plan["steps"][1]["depends_on"],["a"])
        np.testing.assert_allclose(d[5],[.04,0,.04])

    def test_topology_retains_initial_offset(self):
        c=grid()
        c.attrs["local_mm"][5,0]+=.04
        c.p[5,0]+=.04
        self.assertEqual(partners(c)[3],5)
        d=Engine(c,job()).solve([exact()])[0]
        np.testing.assert_allclose(d[5],[-.05,0,.02])


if __name__ == "__main__":
    unittest.main()
