"""Numerical brush contracts. Does not judge the visual quality of a sculpt."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from agent_sculpt_workflow_addon.volume import deform, falloff


class BrushDomain(unittest.TestCase):
    def test_mirror_volume_survives_asymmetric_sampling_and_respects_isolation(self):
        cage=np.array([[1.,0,0],[-.97,0,0],[-1.04,0,0],[-1.,0,.01],[0,0,0]])
        allowed=np.array([True,True,True,False,True])
        for scale in (1.e-5,1.,1.e5):
            p=cage*scale
            for side in (1.,-1.):
                f=falloff(p,[],[scale*side,0,0],.3*scale,surface=False,
                          mirror_volume=True,allowed=allowed)
                np.testing.assert_allclose(f,[1,1,1,0,0])
        with self.assertRaises(ValueError):
            falloff(cage,[],[1.,0,0],.3,surface=True,mirror_volume=True)

    def test_two_seeds_do_not_propagate_through_mask(self):
        p=np.array([[i,0,0] for i in range(-3,4)])
        e=np.array([(i,i+1) for i in range(6)])
        f=falloff(p,e,[3.,0,0],10,seed=[0,6],inner=1.,
                  allowed=np.array([1,1,0,1,0,1,1]))
        np.testing.assert_equal(f,[1,1,0,0,0,1,1])

    def setUp(self):
        # Two nearly coincident but disconnected layers.
        self.p = np.array([[i, 0, z] for z in (0, 1.e-5) for i in range(5)])
        self.e = np.array([(i, i+1) for i in range(9) if i != 4])

    def test_volume_and_surface_are_different(self):
        a = falloff(self.p, self.e, self.p[0], 4, inner=0)
        b = falloff(self.p, self.e, self.p[0], 4, surface=False, inner=0)
        np.testing.assert_allclose(a[:5], [1, 0.896484375, .5, .103515625, 0])
        np.testing.assert_array_equal(a[5:], 0)
        np.testing.assert_allclose(b[:5], a[:5])
        self.assertGreater(b[5], .99)

    def test_mask_barrier_and_protected_hit(self):
        domain = np.ones(len(self.p), bool)
        domain[2] = False
        w = falloff(self.p, self.e, self.p[0], 100, allowed=domain, seed=0)
        np.testing.assert_array_equal(w[2:], 0)
        np.testing.assert_array_equal(falloff(self.p, self.e, self.p[2], 100, allowed=domain), 0)
        np.testing.assert_array_equal(falloff(self.p, self.e, [0, 0, 4], .1), 0)
        np.testing.assert_array_equal(falloff(self.p, self.e, self.p[0], 100, allowed=domain,
                                               seed=[0, 1, 2, 4])[:5], [1, 1, 0, 1, 1])

    def test_face_set_front_and_hard_edge(self):
        # A seed patch stays at full strength, falloff begins at its boundary.
        np.testing.assert_allclose(falloff(self.p, self.e, self.p[1], 2, seed=[0, 1, 2],
                                            inner=0)[:5], [1, 1, 1, .5, 0])
        np.testing.assert_array_equal(falloff(self.p, self.e, self.p[0], 1, inner=1),
                                      [1, 1, 0, 0, 0, 0, 0, 0, 0, 0])

    def test_surface_distance_follows_real_lengths(self):
        p = [[0, 0, 0], [0, 10, 0], [2, 0, 0], [1, 0, 0]]
        # Same endpoint reachable via a long and short path.
        e = [(0, 1), (1, 2), (0, 3), (3, 2)]
        w = falloff(p, e, p[0], 4, inner=0)
        self.assertAlmostEqual(w[2], .5)
        self.assertEqual(w[1], 0.)

    def test_scale_independent_from_units(self):
        expected = falloff(self.p, self.e, self.p[1], 2.7)
        for unit in [1e-12, .001, 100, 1e10]:
            np.testing.assert_allclose(falloff(self.p*unit, self.e, self.p[1]*unit, 2.7*unit), expected)

    def test_bad_domains_are_rejected(self):
        for kw in [dict(radius=0), dict(radius=np.nan), dict(seed=-1), dict(seed=.8),
                   dict(seed=[]), dict(seed=[1, 10]), dict(allowed=[1]), dict(inner=1.01)]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                falloff(self.p, self.e, self.p[0], **dict({"radius": 1}, **kw))
        with self.assertRaises(ValueError):
            falloff(self.p, [[0, -1]], self.p[0], 1)


class ReversibleBrushes(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[-2., 0., 0.], [0., 0., 1.], [2., 0., 0.], [3., 0., 2.]])
        self.e = [(0, 1), (1, 2), (2, 3)]
        self.normals = np.tile([0., -2., 0.], (4, 1))

    def run_brush(self, w, **spec):
        return deform(self.p, self.e, self.normals, w, spec)

    def test_reset_and_masks_for_every_brush(self):
        original = self.p.copy()
        w = [0, .5, 1, 0]
        for spec in [dict(kind="grab", delta=[1, 2, 3]), dict(kind="inflate", distance=.5),
                     dict(kind="scale", factors=[2., 1., 1.]), dict(kind="smooth", iterations=3),
                     dict(kind="twist", axis=[1, 0, 0], angle=1.)]:
            out = self.run_brush(w, **spec)
            np.testing.assert_array_equal(out[[0, 3]], self.p[[0, 3]])
            np.testing.assert_array_equal(self.run_brush(w, strength=0, **spec), original)
            np.testing.assert_array_equal(self.p, original)
            self.assertFalse(np.shares_memory(self.p, out))
            np.testing.assert_array_equal(out, self.run_brush(w, **spec))

    def test_axis_scale_and_center(self):
        out = self.run_brush([1, 1, 1, 0], kind="scale", factors=[1.5, 1, 1], mirror_x=True)
        np.testing.assert_array_equal(out[:, 0], [-3, 0, 3, 3])
        out = self.run_brush([1, 1, 0, 0], kind="scale", factors=[1.5, 1, 1])
        np.testing.assert_array_equal(out[:, 0], [-2.5, .5, 2, 3])
        out = self.run_brush([1, 1, 1, 0], kind="scale", factors=[2, 1, 1],
                             mirror_x=True, center=[1, 0, 0])
        np.testing.assert_array_equal(out[:, 0], [-3, 0, 3, 3])

    def test_side_center_scales_paired_lobes_and_clamps_midline(self):
        lobes = np.array([[-3., 0., 0.], [-2., 0., 0.], [-1., 0., 0.],
                          [0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [3., 0., 0.]])
        out = deform(lobes, [], None, [1, 1, 1, 1, 1, 1, 1],
                     dict(kind="scale", factors=[1.5, 1, 1], mirror_x=True, side_center=True))
        np.testing.assert_allclose(out[:, 0], [-3.5, -2., -0.5, 0., 0.5, 2., 3.5])
        near = np.array([[-0.05, 0., 0.], [-1., 0., 0.], [0.05, 0., 0.], [1., 0., 0.]])
        clamped = deform(near, [], None, [1, 1, 1, 1],
                         dict(kind="scale", factors=[1.5, 1, 1], mirror_x=True, side_center=True))
        np.testing.assert_allclose(clamped[:, 0], [0., -1.2375, 0., 1.2375])
        tw = deform(lobes, [], None, [1, 0, 1, 0, 1, 0, 1],
                    dict(kind="twist", axis=[0, 0, 1], angle=np.pi / 2,
                         mirror_x=True, side_center=True))
        np.testing.assert_allclose(tw[[0, 2, 4, 6], 0], [-2., -2., 2., 2.], atol=1e-12)
        np.testing.assert_allclose(tw[[0, 2, 4, 6], 1], [1., -1., -1., 1.], atol=1e-12)
        with self.assertRaises(ValueError):
            self.run_brush([1]*4, kind="scale", factors=[1.2, 1, 1],
                           mirror_x=True, side_center=True, center=[1, 0, 0])
        with self.assertRaises(ValueError):
            self.run_brush([1]*4, kind="scale", factors=[1.2, 1, 1],
                           mirror_x=True, side_center="yes")

    def test_mirror_grab_and_negative_driving_side(self):
        out = self.run_brush([1, 1, 1, 0], kind="grab", delta=[-.5, 1, 1], mirror_x=True,
                             center=[-2, 0, 0], strength=.5)
        np.testing.assert_array_equal(out[:3] - self.p[:3],
                                      [[-.25, .5, .5], [0, .5, .5], [.25, .5, .5]])

    def test_inflate_and_retract(self):
        for d in [.01, -.3]:
            out = self.run_brush([0, .5, 1, 0], kind="inflate", distance=d)
            np.testing.assert_allclose(out[:, 1], [0, -.5*d, -d, 0])

    def test_mirrored_grab_holds_float32_seam_across_scales(self):
        for size in (1.e-6, 1., 1.e6):
            p = self.p.copy() * size
            p[1, 0] = 1.e-7 * size
            moved = deform(p, self.e, None, [1, 1, 1, 0],
                           dict(kind='grab', mirror_x=True, delta=[size, 0, size]))
            np.testing.assert_array_equal(moved[:, 0], [-3*size, p[1, 0], 3*size, 3*size])
            self.assertEqual(moved[1, 2], 2*size)

    def test_invalid_scale_is_rejected_even_when_feathered(self):
        with self.assertRaises(ValueError):
            self.run_brush([.1]*4, kind='scale', factors=[-1, 1, 1])

    def test_twist_uses_angular_falloff_and_mirrored_handedness(self):
        out = self.run_brush([.5, 0, .5, 0], kind="twist", axis=[0, 0, 4], angle=np.pi,
                             mirror_x=True, center=[1, 0, 0])
        np.testing.assert_allclose(out[[0, 2]], [[-1, 1, 0], [1, 1, 0]], atol=1.e-12)

    def test_smooth_anchored_by_protected_neighbors(self):
        out = self.run_brush([0, 1, 0, 0], kind="smooth", iterations=1)
        np.testing.assert_array_equal(out[1], [0, 0, .5])
        np.testing.assert_array_equal(deform(self.p, [], None, [1]*4, dict(kind="smooth")), self.p)

    def test_invalid_requests_never_leak_bad_coordinates(self):
        for spec in [dict(kind="scale", factors=[0., 1., 1.]), dict(kind="twist", axis=[0]*3, angle=1.),
                     dict(kind="inflate", distance=np.inf), dict(kind="grab", delta=[np.nan, 0, 0]),
                     dict(kind="smooth", iterations=1.5), dict(kind="other")]:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                self.run_brush([1]*4, **spec)
        for w in ([0]*4, [2]*4, [np.nan]*4):
            with self.subTest(w=w), self.assertRaises(ValueError):
                self.run_brush(w, kind="inflate", distance=1.)

    def test_all_mirrored_brushes_enforce_midline_wall_and_clearance(self):
        # Symmetric strip straddling X=0 with near-midline vertices at +-0.02
        p = np.array([[-0.5, 0., 0.], [-0.02, 0., 0.], [0.02, 0., 0.], [0.5, 0., 0.]])
        e = [(0, 1), (1, 2), (2, 3)]
        n_inward = np.array([[1., 0., 0.], [1., 0., 0.], [-1., 0., 0.], [-1., 0., 0.]])
        w = [1., 1., 1., 1.]
        # Mirrored grab pushing strongly inward toward X=0 must never cross
        g0 = deform(p, e, None, w, dict(kind="grab", delta=[-0.2, 0., 0.], mirror_x=True))
        self.assertGreaterEqual(g0[2, 0], 0.)
        self.assertLessEqual(g0[1, 0], 0.)
        # With explicit midline_clearance=0.01, near-midline points keep >= 0.01 clearance
        g1 = deform(p, e, None, w, dict(kind="grab", delta=[-0.2, 0., 0.], mirror_x=True, midline_clearance=0.01))
        np.testing.assert_allclose(g1[[1, 2], 0], [-0.01, 0.01])
        # Vertex already closer than clearance (0.005 < 0.01) is not pushed outward beyond its original |x|
        p_tight = np.array([[-0.5, 0., 0.], [-0.005, 0., 0.], [0.005, 0., 0.], [0.5, 0., 0.]])
        g2 = deform(p_tight, e, None, w, dict(kind="grab", delta=[-0.2, 0., 0.], mirror_x=True, midline_clearance=0.01))
        np.testing.assert_allclose(g2[[1, 2], 0], [-0.005, 0.005])
        # Inflate pushing inward also respects midline wall
        inf = deform(p, e, n_inward, w, dict(kind="inflate", distance=0.1, mirror_x=True, midline_clearance=0.005))
        self.assertGreaterEqual(inf[2, 0], 0.005 - 1e-12)
        self.assertLessEqual(inf[1, 0], -0.005 + 1e-12)
        # Smooth with mirror_x never pulls vertices across X=0
        p_skew = np.array([[-0.5, 0., 0.], [-0.01, 0., 0.], [0.005, 0., 0.], [0.5, 0., 0.]])
        sm = deform(p_skew, [(0, 1), (1, 2), (2, 3), (0, 2)], None, [0., 1., 1., 0.],
                    dict(kind="smooth", iterations=10, mirror_x=True, midline_clearance=0.002))
        self.assertLessEqual(sm[1, 0], -0.002 + 1e-12)
        self.assertGreaterEqual(sm[2, 0], 0.002 - 1e-12)
        # Twist crossing X=0 is also clamped
        tw = deform(p, e, None, w, dict(kind="twist", axis=[0, 0, 1], angle=np.pi,
                                        mirror_x=True, center=[0.1, 0., 0.], midline_clearance=0.005))
        self.assertGreaterEqual(tw[2, 0], 0.005 - 1e-12)
        self.assertLessEqual(tw[1, 0], -0.005 + 1e-12)

    def test_smooth_modes_taubin_tangential_delta_diffuse_weighted_and_symmetrize(self):
        # Build a 5x5 curved dome grid (z = 1 - 0.1*(x^2+y^2)) with an uneven interior vertex & bump
        xs = np.linspace(-2., 2., 5)
        ys = np.linspace(-2., 2., 5)
        pts = []
        for y in ys:
            for x in xs:
                pts.append([x, y, 1. - 0.1 * (x * x + y * y)])
        ref = np.array(pts, dtype=np.float64)
        # Add a sharp native detail on ref at center (idx 12)
        ref_detail = ref.copy()
        ref_detail[12, 2] += 0.4
        edges = []
        topo = []
        starts = []
        for j in range(4):
            for i in range(4):
                a, b, c, d = j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i
                starts.append(len(topo))
                topo.extend([a, b, c, d])
                edges.extend([(a, b), (b, c), (c, d), (d, a)])
        edges = sorted({tuple(sorted(e)) for e in edges})
        # Interior mask: border fixed (w=0), interior editable (w=1)
        w = np.zeros(len(ref))
        for j in range(1, 4):
            for i in range(1, 4):
                w[j * 5 + i] = 1.
        # Approximate outward normals (+Z biased)
        normals = np.zeros_like(ref)
        normals[:, 2] = 1.
        normals[:, 0] = 0.2 * ref[:, 0]
        normals[:, 1] = 0.2 * ref[:, 1]
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)

        # 1) Taubin preserves dome height much better than uniform while smoothing noise
        noisy = ref.copy()
        noisy[12, 2] += 0.25
        u_out = deform(noisy, edges, normals, w, dict(kind="smooth", mode="uniform", iterations=8))
        t_out = deform(noisy, edges, normals, w, dict(kind="smooth", mode="taubin", iterations=8, lam=0.5, mu=-0.53))
        self.assertGreater(t_out[12, 2], u_out[12, 2])
        self.assertLess(abs(t_out[12, 2] - ref[12, 2]), 0.25)
        with self.assertRaises(ValueError):
            deform(noisy, edges, normals, w, dict(kind="smooth", mode="taubin", lam=0.5, mu=-0.45))

        # 2) Tangential relaxation equalizes shifted spacing with ZERO normal displacement
        skew = ref.copy()
        skew[12, 0] += 0.35
        flat_n = np.tile([0., 0., 1.], (len(ref), 1))
        tan_out = deform(skew, edges, flat_n, w, dict(kind="smooth", mode="tangential", iterations=6))
        np.testing.assert_allclose(tan_out[:, 2], skew[:, 2], atol=1e-12)
        self.assertLess(abs(tan_out[12, 0]), 0.2)

        # 3) delta_diffuse smooths added sculptural noise while preserving native ref_detail bump!
        sculpted = ref_detail.copy()
        sculpted[w > 0, 2] += 0.5  # broad lift
        sculpted[7, 2] += 0.2      # unwanted ripple in sculpted delta
        dd_out = deform(sculpted, edges, normals, w,
                        dict(kind="smooth", mode="delta_diffuse", iterations=8, lam=0.35, preserve_volume=True),
                        reference=ref_detail)
        # Center native detail spike relative to its immediate neighbors is preserved!
        orig_detail_jump = ref_detail[12, 2] - ref_detail[[7, 11, 13, 17], 2].mean()
        new_detail_jump = dd_out[12, 2] - dd_out[[7, 11, 13, 17], 2].mean()
        self.assertGreater(new_detail_jump, orig_detail_jump * 0.75)
        # Ripple at vertex 7 was damped relative to sculpted
        self.assertLess(dd_out[7, 2] - ref_detail[7, 2], sculpted[7, 2] - ref_detail[7, 2])
        with self.assertRaises(ValueError):
            deform(sculpted, edges, normals, w, dict(kind="smooth", mode="delta_diffuse", lam=0.6), reference=ref_detail)
        with self.assertRaises(ValueError):
            deform(sculpted, edges, normals, w, dict(kind="smooth", mode="delta_diffuse"))

        # 4) inverse_length & cotangent with preserve_volume
        il_out = deform(noisy, edges, normals, w,
                        dict(kind="smooth", mode="inverse_length", iterations=5, preserve_volume=True))
        cot_out = deform(noisy, edges, normals, w,
                         dict(kind="smooth", mode="cotangent", iterations=5, preserve_volume=True),
                         faces=(np.array(topo), np.array(starts)))
        self.assertTrue(np.isfinite(il_out).all() and np.isfinite(cot_out).all())
        self.assertGreater(il_out[w > 0, 2].mean(), u_out[w > 0, 2].mean())
        self.assertGreater(cot_out[w > 0, 2].mean(), u_out[w > 0, 2].mean())

        # 5) symmetrize=True averages bilateral smooth delta exactly
        pairs = np.array([j * 5 + (4 - i) for j in range(5) for i in range(5)], dtype=np.int32)
        asym = ref.copy()
        asym[11, 2] += 0.3  # left side bump only
        sym_out = deform(asym, edges, normals, w,
                         dict(kind="smooth", mode="uniform", iterations=3, mirror_x=True, symmetrize=True),
                         pairs=pairs)
        d_left = sym_out[11] - asym[11]
        d_right = sym_out[13] - asym[13]
        np.testing.assert_allclose(d_left[0], -d_right[0], atol=1e-12)
        np.testing.assert_allclose(d_left[1:], d_right[1:], atol=1e-12)

    def test_single_sided_midline_guard_and_validation(self):
        p = np.array([[-0.5, 0., 0.], [-0.02, 0., 0.], [0.02, 0., 0.], [0.5, 0., 0.]])
        e = [(0, 1), (1, 2), (2, 3)]
        w = [0., 0., 1., 1.]
        # Without mirror_x, guard_midline=True prevents crossing X=0
        g0 = deform(p, e, None, w, dict(kind="grab", delta=[-0.1, 0., 0.], mirror_x=False, guard_midline=True))
        self.assertEqual(g0[2, 0], 0.)
        self.assertEqual(g0[1, 0], -0.02)
        # Explicit midline_clearance works even when mirror_x=False
        g1 = deform(p, e, None, w, dict(kind="grab", delta=[-0.1, 0., 0.], mirror_x=False, midline_clearance=0.01))
        np.testing.assert_allclose(g1[2, 0], 0.01)
        # Invalid midline params fail closed even when mirror_x=False
        for bad in (dict(midline_clearance=-0.01), dict(seam_tol=-1e-4), dict(guard_midline="yes")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                deform(p, e, None, w, dict(kind="grab", delta=[0., 0., 0.1], mirror_x=False, **bad))

    def test_rigid_follow_preserves_landmarks_across_scale_smooth_and_islands(self):
        # Build a symmetric pair of curved grids (left/right domes at x = +-1.0)
        # each with a protruding 3x3 landmark cap near its tilted center.
        def build_dome(sign_x):
            u = np.linspace(-0.4, 0.4, 9)
            v = np.linspace(-0.4, 0.4, 9)
            pts = []
            for y in v:
                for x in u:
                    r2 = x * x + y * y
                    # Curved tilted dome: higher near center, slanted in +x*sign_x
                    z = 0.35 * np.exp(-2.0 * r2) + 0.18 * x
                    pts.append([sign_x * (1.0 + x), y, z])
            pts = np.array(pts, dtype=np.float64)
            # Protrude 3x3 cap at grid indices (3..5, 3..5) along local normal
            cap = np.zeros(len(pts), dtype=bool)
            for j in range(3, 6):
                for i in range(3, 6):
                    cap[j * 9 + i] = True
            pts[cap, 2] += 0.08
            pts[4 * 9 + 4, 2] += 0.03  # central tip
            edges = []
            for j in range(8):
                for i in range(8):
                    a, b, c, d = j * 9 + i, j * 9 + i + 1, (j + 1) * 9 + i + 1, (j + 1) * 9 + i
                    edges.extend([(a, b), (b, c), (c, d), (d, a)])
            edges = sorted({tuple(sorted(pair)) for pair in edges})
            return pts, np.array(edges, dtype=np.intp), cap

        p_pos, e_pos, cap_pos = build_dome(+1.0)
        p_neg, e_neg, cap_neg = build_dome(-1.0)
        n_half = len(p_pos)
        p = np.vstack([p_pos, p_neg])
        edges = np.vstack([e_pos, e_neg + n_half])
        rigid = np.r_[cap_pos, cap_neg]
        w = np.ones(len(p), dtype=np.float64)

        # 1) Scale without rigid_follow inflates the landmark diameter by ~1.4x
        raw = deform(p, edges, None, w, dict(kind="scale", factors=[1.35, 1.45, 1.35],
                                             mirror_x=True, side_center=True))
        cap_idx = np.flatnonzero(cap_pos)
        orig_span = float(np.linalg.norm(p[cap_idx[0]] - p[cap_idx[-1]]))
        raw_span = float(np.linalg.norm(raw[cap_idx[0]] - raw[cap_idx[-1]]))
        self.assertGreater(raw_span / orig_span, 1.30)

        # 2) Scale WITH rigid_follow preserves EVERY internal pairwise distance to 1e-12
        #    while translating & rotating both left and right caps independently and symmetrically!
        out = deform(p, edges, None, w,
                     dict(kind="scale", factors=[1.35, 1.45, 1.35],
                          mirror_x=True, side_center=True, rigid_blend=2),
                     rigid_follow=rigid)
        # Pairwise distances inside +X cap and -X cap are strictly rigid
        for side_idx in (np.flatnonzero(cap_pos), np.flatnonzero(cap_neg) + n_half):
            d0 = np.linalg.norm(p[side_idx][:, None, :] - p[side_idx][None, :, :], axis=-1)
            d1 = np.linalg.norm(out[side_idx][:, None, :] - out[side_idx][None, :, :], axis=-1)
            np.testing.assert_allclose(d1, d0, atol=1e-12)
        # The cap actually moved outward with the enlarged dome (matching its anchor ring shift!)
        self.assertGreater(out[cap_idx, 2].mean() - p[cap_idx, 2].mean(), 0.01)
        ring1 = np.array([j * 9 + i for j in range(2, 7) for i in range(2, 7)
                          if not (3 <= j <= 5 and 3 <= i <= 5)])
        anchor_shift_z = float(raw[ring1, 2].mean() - p[ring1, 2].mean())
        cap_shift_z = float(out[cap_idx, 2].mean() - p[cap_idx, 2].mean())
        self.assertGreater(anchor_shift_z, 0.01)
        self.assertAlmostEqual(cap_shift_z, anchor_shift_z, delta=0.002)
        # Left and right caps moved symmetrically across X=0
        c_pos = out[cap_idx].mean(axis=0)
        c_neg = out[np.flatnonzero(cap_neg) + n_half].mean(axis=0)
        np.testing.assert_allclose(c_pos[0], -c_neg[0], atol=1e-12)
        np.testing.assert_allclose(c_pos[1:], c_neg[1:], atol=1e-12)
        # Strength=0 restores original bit-for-bit
        zero = deform(p, edges, None, w,
                      dict(kind="scale", factors=[1.35, 1.45, 1.35], strength=0.,
                           mirror_x=True, side_center=True, rigid_blend=2),
                      rigid_follow=rigid)
        np.testing.assert_array_equal(zero, p)

        # 3) Smooth WITH rigid_follow preserves protruding cap height instead of flattening it
        sm_raw = deform(p, edges, None, w, dict(kind="smooth", mode="uniform", iterations=8))
        sm_rig = deform(p, edges, None, w, dict(kind="smooth", mode="uniform", iterations=8, rigid_blend=2),
                        rigid_follow=rigid)
        tip = 4 * 9 + 4
        base_ring = [3 * 9 + 3, 3 * 9 + 5, 5 * 9 + 3, 5 * 9 + 5]
        h_orig = p[tip, 2] - p[base_ring, 2].mean()
        h_raw = sm_raw[tip, 2] - sm_raw[base_ring, 2].mean()
        h_rig = sm_rig[tip, 2] - sm_rig[base_ring, 2].mean()
        self.assertLess(h_raw, h_orig * 0.65)
        np.testing.assert_allclose(h_rig, h_orig, atol=1e-3)

        # 4) Hard lock is never violated even inside rigid_follow or blend band
        lock = np.zeros(len(p), dtype=bool)
        lock[cap_idx[0]] = True
        locked_out = deform(p, edges, None, (~lock).astype(float),
                            dict(kind="scale", factors=[1.3, 1.3, 1.3], rigid_blend=2),
                            rigid_follow=rigid, hard_lock=lock)
        np.testing.assert_array_equal(locked_out[cap_idx[0]], p[cap_idx[0]])

        # 5) Detached island (no edges to surrounding mesh) translates rigidly without distortion
        island = np.array([[1.0, 0., 0.], [1.1, 0., 0.], [1.0, 0.1, 0.], [1.0, 0., 0.1]])
        island_e = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
        isl_out = deform(island, island_e, None, [1., 1., 1., 1.],
                         dict(kind="scale", factors=[2.0, 1.5, 1.0], center=[0., 0., 0.], rigid_blend=0),
                         rigid_follow=[1, 1, 1, 1])
        d0 = np.linalg.norm(island[:, None, :] - island[None, :, :], axis=-1)
        d1 = np.linalg.norm(isl_out[:, None, :] - isl_out[None, :, :], axis=-1)
        np.testing.assert_allclose(d1, d0, atol=1e-12)
        self.assertGreater(isl_out[:, 0].mean(), island[:, 0].mean() + 0.9)

        # 6) Rigid landmark pushed past midline still obeys midline_clearance
        near_p = np.array([[0.02, 0., 0.], [0.05, 0., 0.], [0.02, 0.03, 0.], [0.05, 0.03, 0.]])
        near_e = [(0, 1), (1, 3), (3, 2), (2, 0)]
        clamped = deform(near_p, near_e, None, [1., 1., 1., 1.],
                         dict(kind="grab", delta=[-0.1, 0., 0.], guard_midline=True, midline_clearance=0.01),
                         rigid_follow=[1, 1, 1, 1])
        self.assertGreaterEqual(clamped[:, 0].min(), 0.01 - 1e-12)

        # 7) Invalid rigid parameters fail closed
        for bad in (dict(rigid_blend=-1), dict(rigid_blend=1.5), dict(rigid_rotate="yes")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                deform(p, edges, None, w, dict(kind="grab", delta=[0., 0., 0.1], **bad), rigid_follow=rigid)


if __name__ == "__main__":
    unittest.main()
