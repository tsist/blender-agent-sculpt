"""Shared batch and studio assessment tests on small synthetic control surfaces."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import agent_sculpt_batch
from agent_sculpt_batch.mesh import Cage
from agent_sculpt_batch.solver import layer_crossing, solve
from agent_sculpt_workflow_addon import coverage


def assessment():
    # Keep the real solver and endpoint checker. Stub the host imports needed
    # for loading the assessment function outside Blender, never any geometry.
    spec = spec_from_file_location("agent_sculpt_batch._edition_test",
                                   TOOLS / "agent_sculpt_batch" / "edition.py")
    module = module_from_spec(spec)
    api = SimpleNamespace(core=SimpleNamespace(millimeters=lambda: 1.),
                          coverage=coverage, surface=None)
    deps = {"bpy": SimpleNamespace(), "agent_sculpt_workflow_addon": api,
            "protocol": SimpleNamespace(atomic_json=None, digest=None, read_json=None),
            "sculpt_cold": SimpleNamespace(eval_state=None)}
    with patch.dict(sys.modules, deps), patch.object(agent_sculpt_batch, "adapter", None, create=True):
        spec.loader.exec_module(module)
    return module._assessment


class SurfaceGuards(unittest.TestCase):
    def setUp(self):
        self.quads = np.array([[0,1,2], [2,3,0], [4,5,6], [6,7,4]], dtype=np.int32)
        self.xyz = np.array([[x*s, y, z*s] for s,y in ((40,0),(3,-1.5))
                             for x,z in ((-1,-1),(1,-1),(1,1),(-1,1))], float)
        self.c = SimpleNamespace(n=len(self.xyz), p=self.xyz)
        self.d = np.zeros_like(self.xyz)

    def test_hidden_layer_crosses_despite_visible_nudge(self):
        self.d[:4,2] = .1
        self.d[4:,1] = 3.
        self.assertIsNotNone(layer_crossing(self.c, self.quads, self.d))
        self.d[4:,1] = .7
        self.assertIsNone(layer_crossing(self.c, self.quads, self.d))

    def test_support_itself_moves_through_fixed_sheet(self):
        self.d[:4,1] = -3.
        self.assertIsNotNone(layer_crossing(self.c, self.quads, self.d))

    def test_large_joint_motion_and_motion_beyond_the_support(self):
        self.d[:] = [75.,200.,400.]
        self.assertIsNone(layer_crossing(self.c, self.quads, self.d))
        # The vertex paths meet the infinite plane far outside the actual quad.
        self.d[:4] = 0.
        self.d[4:] = [120.,3.,0.]
        self.assertIsNone(layer_crossing(self.c, self.quads, self.d))

    def test_no_crossing_within_one_connected_surface(self):
        connected = np.vstack((self.quads, [[1,5,6], [6,2,1]]))
        self.d[4:,1] = 3.
        self.assertIsNone(layer_crossing(self.c, connected, self.d))

    def test_loose_only_motion_cannot_be_signed(self):
        class Triangle:
            def __len__(self):
                return 1
            def foreach_get(self, field, out):
                out[:] = [0,1,2] if field == "vertices" else [0]

        original = np.array([[-2,-2,0],[2,-2,0],[0,2,0],[0,0,1]], np.float32)
        cage = Cage(original, [[0,1],[1,2],[2,0]], [0,1,2], [0])
        mesh = SimpleNamespace(vertices=original, loops=cage.loops, polygons=[0],
                               loop_triangles=Triangle(), calc_loop_triangles=lambda: None)
        obj = SimpleNamespace(data=mesh, matrix_world=np.eye(4))
        recipe = dict(target="base", regions={"all":{"ids":[0,1,2,3]}}, allow="all", max_mm=1,
                      controls=[dict(id="lift", kind="grab", seeds=[3], radius_mm=0, delta_mm=[0,0,.2])])
        delta, domain, plan = solve(cage, recipe)
        points = (original + delta).astype(np.float32)
        pred = "signature", points, points-original, delta, domain, plan
        result = assessment()(obj, cage, original, pred, recipe, False)
        self.assertEqual(result["reasons"], ["no_surface_effect"])
        self.assertFalse(result["ready"])
        self.assertNotIn("signature", result)


if __name__ == "__main__":
    unittest.main()
