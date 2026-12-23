"""Read-only selection tests with Blender-style mesh collections."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from agent_sculpt_workflow_addon.influence import _Surface, compute, mirror_weights, protect
from agent_sculpt_workflow_addon.section import _visible


class Collection(list):
    def foreach_get(self, name, out):
        out[:] = np.array([getattr(item, name) for item in self]).ravel()


def build(positions, faces):
    mesh = NS(vertices=Collection(), edges=Collection(), polygons=Collection(),
              loops=Collection(), attributes={}, is_editmode=False)
    for p in positions:
        mesh.vertices.append(NS(co=p, hide=False, select=False, groups=[]))
    edge_ids = {}
    for f in faces:
        mesh.polygons.append(NS(loop_total=len(f), hide=False, select=False,
                                material_index=0, normal=(0., 0., 1.)))
        for a, b in zip(f, f[1:] + f[:1]):
            pair = tuple(sorted((a, b)))
            if pair not in edge_ids:
                edge_ids[pair] = len(mesh.edges)
                mesh.edges.append(NS(vertices=pair, hide=False, use_seam=False,
                                     use_edge_sharp=False))
            mesh.loops.append(NS(vertex_index=a, edge_index=edge_ids[pair]))
    return NS(data=mesh, type="MESH", mode="OBJECT", vertex_groups={})


def ribbon(n=4):
    return build([(x - n / 2, y, 0.) for x in range(n + 1) for y in (0., 1.)],
                 [(i, i + 2, i + 3, i + 1) for i in range(0, 2 * n, 2)])


def attr(domain, kind, values):
    return NS(domain=domain, data_type=kind,
              data=Collection(NS(value=v) for v in values))


class Influence(unittest.TestCase):
    def setUp(self):
        self.obj = ribbon()
        self.m = self.obj.data

    def check(self, expected, **spec):
        np.testing.assert_allclose(compute(self.obj, spec), np.repeat(expected, 2))

    def test_mask_priority_soft_and_hidden(self):
        self.m.attributes[".sculpt_mask"] = attr("POINT", "FLOAT",
                                                 [1., 1., .75, .75] + [0.] * 6)
        self.m.polygons[-1].hide = True
        self.check([0., .25, 1., 0., 0.], mirror_x=True)
        np.testing.assert_array_equal(protect(self.obj),
                                      np.repeat([1, 0, 0, 1, 1], 2))
        self.m.vertices[0].hide = True
        self.m.edges[0].hide = True
        free = compute(self.obj, {}, use_mask=False)
        self.assertEqual(free[1], 1.)
        self.assertEqual(free[0], 0.)
        self.assertEqual(free[2], 0.)
        self.assertEqual(free[-1], 0.)
        self.assertFalse(protect(self.obj, use_mask=False)[1])

    def test_face_set_smart_and_material(self):
        self.m.attributes[".sculpt_face_set"] = attr("FACE", "INT", [1, 1, 2, 1])
        self.m.polygons[1].material_index = 1
        self.check([1, 1, 0, 0, 0], mode="smart", seed_face=0)
        self.check([1, 1, 1, 0, 0], mode="smart", seed_face=0, stop_material=False)
        self.check([1, 1, 1, 1, 1], mode="linked", seed_face=0)
        self.check([0, 0, 1, 1, 0], mode="face_set", seed_face=2)
        self.check([0, 1, 1, 0, 0], mode="material", seed_face=1)
        self.check([0, 1, 1, 0, 0], face_sets=[1, 2], materials=[1])
        self.check([0, 0, 0, 0, 0], face_sets=[2], materials=[1])

    def test_smart_seam_sharp_and_angle(self):
        edge = next(e for e in self.m.edges if e.vertices == (4, 5))
        for prop in ("use_seam", "use_edge_sharp"):
            setattr(edge, prop, True)
            self.check([1, 1, 1, 0, 0], mode="smart", seed_face=0, grow=10)
            setattr(edge, prop, False)
        self.m.polygons[2].normal = (0., 1., 0.)
        self.check([1, 1, 1, 0, 0], mode="smart", seed_face=0, angle=89)
        self.check([1, 1, 1, 1, 1], mode="smart", seed_face=0, angle=90)
        self.m.polygons[2].normal = (0., 0., 1.)
        crease = [0.0] * len(self.m.edges)
        crease[self.m.edges.index(edge)] = 0.8
        self.m.attributes["crease_edge"] = attr("EDGE", "FLOAT", crease)
        self.check([1, 1, 1, 1, 1], mode="smart", seed_face=0, stop_crease=False)
        self.check([1, 1, 1, 0, 0], mode="smart", seed_face=0, stop_crease=True)

    def test_disconnected_surface_and_point_contact(self):
        obj = build([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, .00001),
                     (0, 1, .00001), (0, 0, .00001), (.1, .1, 0), (-1, 0, 0)],
                    [(0, 1, 2), (3, 4, 5), (0, 6, 7)])
        np.testing.assert_array_equal(compute(obj, dict(mode="linked", seed_face=0)),
                                      [1, 1, 1, 0, 0, 0, 0, 0])

    def test_cannot_cross_mask_by_growing_or_flooding(self):
        self.m.attributes[".sculpt_mask"] = attr("POINT", "FLOAT", [0]*4+[1]*2+[0]*4)
        self.m.vertices[0].select = True
        for mode in ("linked", "smart"):
            self.check([1, 1, 0, 0, 0], mode=mode, seed_face=0)
        self.check([1, 1, 0, 0, 0], selected=True, grow=8)
        self.check([1, 1, 0, 1, 1], selected=True, grow=8, mirror_x=True)

    def test_defer_soft_mask_without_crossing_hard_mask(self):
        mask = np.repeat([0., .75, 1., .5, 0.], 2)
        self.m.attributes[".sculpt_mask"] = attr("POINT", "FLOAT", mask)
        self.m.vertices[0].select = True
        for spec in (dict(mode="linked", seed_face=0), dict(mode="smart", seed_face=0),
                     dict(selected=True, grow=8)):
            with self.subTest(spec=spec):
                w = compute(self.obj, spec, use_mask="barrier")
                np.testing.assert_equal(w, np.repeat([1, 1, 0, 0, 0], 2))
                np.testing.assert_equal(w * (1. - mask), compute(self.obj, spec))
                np.testing.assert_equal(compute(self.obj, spec, use_mask=False), np.ones(10))

    def test_modifier_hidden_sheet_and_section(self):
        self.obj.vertex_groups["Outer"] = NS(index=0)
        for v in self.m.vertices[:4]:
            v.groups = [NS(group=0, weight=1.)]
        self.m.vertices[4].groups = [NS(group=0, weight=.5)]
        mod = NS(type="MASK", show_viewport=True, mode="VERTEX_GROUP",
                 vertex_group="Outer", threshold=.5, invert_vertex_group=False)
        self.obj.modifiers = [mod]
        self.check([1, 1, 0, 0, 0], mirror_x=True, grow=8)
        np.testing.assert_equal(protect(self.obj, use_mask=False), np.repeat([0, 0, 1, 1, 1], 2))
        with self.assertRaises(ValueError):
            compute(self.obj, dict(mode="linked", seed_face=1))
        mod.invert_vertex_group = True
        self.check([0, 0, 1, 1, 1], mirror_x=True)
        self.m.attributes[".sculpt_mask"] = attr("POINT", "FLOAT", [0]*8+[1]*2)
        cage = _Surface(self.obj, True, respect_modifiers=False)
        _, _, faces, rim, _ = _visible(cage, dict(axis="X", factor=.7), None)
        np.testing.assert_equal(faces, [1, 1, 0, 0])
        self.assertEqual([e.vertices for e, pick in zip(self.m.edges, rim) if pick], [(4, 5)])
        mod.show_viewport = False
        self.check([1, 1, 1, 1, 0])

    def test_selected_grow_shrink_and_feather(self):
        self.m.polygons[1].select = True
        self.check([0, 1, 1, 0, 0], selected=True)
        self.check([1, 1, 1, 1, 0], selected=True, grow=1)
        self.check([0, 0, 0, 0, 0], selected=True, grow=-1)
        self.check([1, 1, 1, .5, 0], selected=True, grow=1, feather=1)
        self.m.vertices[-1].select = True
        self.assertEqual(compute(self.obj, {"selected": True})[-1], 1.)

    def test_section_uses_working_shape(self):
        cage = Collection(NS(co=(-v.co[0], *v.co[1:])) for v in self.m.vertices)
        surface = _Surface(self.obj, True, respect_modifiers=False)
        _, _, faces, rim, _ = _visible(surface, dict(axis="X", factor=.25), None,
                                        cage=cage)
        np.testing.assert_equal(faces, [0, 0, 0, 1])
        self.assertEqual([e.vertices for e, pick in zip(self.m.edges, rim) if pick], [(6, 7)])

    def test_weighted_groups_and_mask(self):
        self.obj.vertex_groups = {"Jaw": NS(index=0), "Lip": NS(index=1)}
        self.m.attributes[".sculpt_mask"] = attr("POINT", "FLOAT", [.5] * 10)
        self.m.vertices[0].groups = [NS(group=0, weight=.25), NS(group=1, weight=.5)]
        w = compute(self.obj, dict(groups=["Jaw", "Lip"], mirror_x=True))
        np.testing.assert_equal(w, [.25] + [0] * 7 + [.25, 0])
        w = compute(self.obj, dict(groups=["Jaw"], invert=True))
        self.assertEqual(w[0], .375)

    def test_mirror_does_not_touch_ambiguous_sheet(self):
        obj = build([(-1, 0, 0), (1, 0, 0), (1, 0, 0), (0, 0, 0)], [(0, 1, 3)])
        np.testing.assert_array_equal(mirror_weights(obj, [1, 0, 0, 0]), [1, 0, 0, 0])

    def test_mirror_respects_explicit_regions(self):
        self.m.attributes[".sculpt_face_set"] = attr("FACE","INT",[1,2,3,4])
        self.check([1,1,0,0,0], mode="smart", seed_face=0, face_sets=[1],
                   mirror_x=True, grow=2)
        self.m.polygons[0].material_index=1
        self.check([1,1,0,0,0], materials=[1], mirror_x=True)

    def test_continuous_bone_region(self):
        self.obj.vertex_groups = {"Upper": NS(index=0), "Lower": NS(index=1)}
        self.m.vertices[2].groups=[NS(group=0,weight=.6),NS(group=1,weight=.4)]
        self.assertAlmostEqual(compute(self.obj,dict(groups=["Upper","Lower"],
                                                   combine_groups=True))[2],1.)

    def test_exclude_and_require_groups_face_sets_materials(self):
        self.obj.vertex_groups = {
            "Torso": NS(index=0),
            "Front": NS(index=1),
            "ArmL": NS(index=2),
            "ArmR": NS(index=3),
        }
        # Columns 0..4 correspond to pairs (0,1), (2,3), (4,5), (6,7), (8,9)
        for idx, v in enumerate(self.m.vertices):
            col = idx // 2
            groups = [NS(group=0, weight=1.0)]
            if col in (1, 2, 3):
                groups.append(NS(group=1, weight=0.5))
            if col == 0:
                groups.append(NS(group=2, weight=1.0))
            if col == 4:
                groups.append(NS(group=3, weight=0.75))
            v.groups = groups
        # Torso \ ArmL excludes col 0, and stays excluded even with mirror_x=True and grow=2
        w = compute(self.obj, dict(groups=["Torso"], exclude_groups=["ArmL"], mirror_x=True, grow=2))
        np.testing.assert_allclose(w, np.repeat([0., 1., 1., 1., 1.], 2))
        # Soft exclusion on ArmR (weight 0.75 -> remaining 0.25)
        w2 = compute(self.obj, dict(groups=["Torso"], exclude_groups=["ArmL", "ArmR"]))
        np.testing.assert_allclose(w2, np.repeat([0., 1., 1., 1., 0.25], 2))
        # require_groups intersects with groups
        w3 = compute(self.obj, dict(groups=["Torso"], require_groups=["Front"]))
        np.testing.assert_allclose(w3, np.repeat([0., 0.5, 0.5, 0.5, 0.], 2))
        # exclude_face_sets and exclude_materials block selection and grow
        self.m.attributes[".sculpt_face_set"] = attr("FACE", "INT", [1, 2, 2, 3])
        self.m.polygons[3].material_index = 1
        self.check([0, 1, 1, 1, 0], exclude_face_sets=[1, 3], grow=2)
        self.check([1, 1, 1, 1, 0], exclude_materials=[1], grow=2)
        # Missing / invalid names fail closed
        for bad in (dict(exclude_groups=["Missing"]), dict(require_groups=["Missing"]),
                    dict(exclude_face_sets=[99]), dict(exclude_materials=[9]),
                    dict(exclude_groups=[1]), dict(exclude_face_sets=[-1])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compute(self.obj, bad)

    def test_bad_selection_does_not_become_full_mesh(self):
        self.m.polygons[-1].hide = True
        for case in [dict(face_sets=[10]), dict(groups=["Wrong"]),
                     dict(materials=[4]), dict(mode="smart", seed_face=3),
                     dict(mode="linked"), dict(mode="smart", seed_face=0, angle=181),
                     dict(selected=1), dict(grow=1.5), dict(fether=5)]:
            with self.subTest(case=case), self.assertRaises(ValueError):
                compute(self.obj, case)
        self.m.attributes[".sculpt_mask"] = attr("POINT", "FLOAT", [float("nan")] * 10)
        with self.assertRaises(ValueError):
            compute(self.obj, {})


if __name__ == "__main__":
    unittest.main()
