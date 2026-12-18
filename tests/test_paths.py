"""Pure topology, calibration and step generation checks, no Blender process."""
from pathlib import Path
import json
import sys
import unittest
import numpy as np

from test_edges import strip, Engine, config
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/blender-agent-sculpt/scripts"))
from sculpt_paths import Paths, Plate, _walk, split_loop


def full():
    c = strip()
    vertices = [[i, *p, 0., 0., 1., 0., False, c.adjacent(i).tolist()] for i, p in enumerate(c.p)]
    faces = [[i, int(i >= 2), 1, [i, i+1, i+6, i+5]] for i in range(4)]
    return dict(detail=dict(vertices=vertices, faces=faces),
                snapshot=dict(identity=dict(vertices=10, faces=4), materials=["strip", "tip"]))


class PathsTest(unittest.TestCase):
    def test_real_seams_only_and_closed_loop_partition(self):
        q = Paths(full())
        self.assertEqual(q.seams(0, 1), [[2, 7]])
        self.assertEqual(q.pieces(1), [[2, 3, 4, 7, 8, 9]])
        self.assertEqual(q.ids(0, 1, lo=[2, 0, 0], hi=[3, 1, 0], exclude={7}), [2, 3, 8])
        a, b = split_loop(q.seams(1)[0], 2, 9)
        self.assertEqual((a[0], a[-1]), (b[0], b[-1]))
        self.assertEqual(set(a) & set(b), {2, 9})
        self.assertEqual(set(a) | set(b), q.slots[1])
        self.assertEqual(sum(len(segment)-1 for segment in q.seams(1, "free")), 5)

    def test_no_shortcut_at_junctions(self):
        segments = list(_walk([(0, 1), (1, 2), (1, 3), (3, 4), (4, 5), (5, 6), (4, 6)]))
        self.assertEqual(sum(len(q)-1 for q in segments), 7)
        self.assertTrue(all(not {1, 4}.intersection(q[1:-1]) for q in segments))

    def test_missing_or_inconsistent_read_rejected(self):
        for part in ("vertices", "faces"):
            q = full()
            q["detail"][part].pop()
            with self.assertRaises(ValueError):
                Paths(q)
        q = full()
        q["detail"]["vertices"][0][-1] = []
        with self.assertRaises(ValueError):
            Paths(q)

    def test_calibrated_axes_and_depth(self):
        for plane, normal, moved in [("XZ", "-Y", [3., 4., 5.]), ("YZ", "+X", [0., 3., 5.])]:
            c = Plate(dict(plane=plane, normal=normal, origin_px=[10, 7], origin_mm=[1., 9.], px_per_mm=2.))
            target = c.target([0., 4., 0.], [14, 15])
            self.assertEqual(target, moved)
            np.testing.assert_allclose(c.px(target), [14, 15])
        with self.assertRaises(ValueError):
            Plate(dict(plane="YZ", normal="-X"))

    def test_steps_execute_in_order_and_preserve_endpoints(self):
        q = Paths(full())
        path = [0, 1, 2, 3, 4]
        steps = q.arc("rim", path, targets={2: [2., .08, 0.]}, relax=.15, smooth=.1, iterations=2)
        d, _, plan = Engine(strip(), config(fixed=["end"])).solve(json.loads(json.dumps(steps)))
        self.assertEqual([s["kind"] for s in plan["steps"]], ["align", "arc_relax", "smooth"])
        self.assertGreater(d[2, 1], 0.)
        np.testing.assert_array_equal(d[[0, 4]], 0)
        self.assertIn("rim-arc_relax", plan["steps"][-1]["depends_on"])

    def test_declines_ambiguous_or_unsafe_inputs(self):
        q = Paths(full())
        for p in ([0, 1, 3], [0, 1, 0], [-1, 0], [0, 1.5, 2], [True, 2, 3], [0, 1]):
            with self.assertRaises(ValueError):
                q.arc("line", p, smooth=.1)
        with self.assertRaises(ValueError):
            q.arc("line", [0, 1, 2], targets={1:[1, 0, 0]}, anchors=[1])
        with self.assertRaises(ValueError):
            split_loop([0, 1, 2], 1, 2)


if __name__ == "__main__":
    unittest.main()
