"""Object-local, unit-independent brushes for the interactive sculpt editor.

The caller owns the reference cage, masks and viewport. Re-evaluate every edit
from that same cage. Nothing is written into the arguments or Blender data.
"""
from heapq import heapify, heappop, heappush

import numpy as np


def _real(value, name, shape=None):
    x = np.asarray(value)
    if x.dtype.kind not in "iuf" or (shape is not None and x.shape != shape):
        raise ValueError(f"Invalid {name}, expected real values of shape {shape}")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite {name}")
    return x


def _positions(xyz):
    p = _real(xyz, "xyz")
    if p.ndim != 2 or p.shape[1] != 3 or not len(p):
        raise ValueError("Expected a nonempty N x 3 cage")
    return p


def _edges(edges, n):
    e = np.asarray(edges)
    if not e.size:
        return np.empty((0, 2), dtype=np.intp)
    if (e.ndim != 2 or e.shape[1] != 2 or e.dtype.kind not in "iu"
            or e.min() < 0 or e.max() >= n):
        raise ValueError("Invalid edge endpoints")
    return e.astype(np.intp, copy=False)


def _weights(x, n, name):
    a = np.asarray(x)
    if a.dtype.kind == "b" and a.shape == (n,):
        return a.astype(float)
    a = _real(a, name, (n,))
    if a.min() < 0 or a.max() > 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return a


def _length(vectors):
    return np.hypot.reduce(vectors, axis=-1)


def _surface_distance(p, edges, sources, limit, domain):
    """Multi-source edge distances. Never tunnel across a masked-out strip."""
    n = len(p)
    distances = np.full(n, np.inf)
    distances[sources] = 0.
    u, v = edges.T
    # Skip interiors of fully selected patches, including large face sets.
    keep = domain[u] & domain[v] & (np.isinf(distances[u]) | np.isinf(distances[v]))
    e = edges[keep]
    if not len(e):
        return distances
    lengths = _length(p[e[:, 0]] - p[e[:, 1]])
    pairs = e.ravel()
    order = np.argsort(pairs, kind="stable")
    start = np.r_[0, np.cumsum(np.bincount(pairs, minlength=n))]
    neighbors = pairs[order ^ 1]
    costs = lengths[order // 2]
    queue = [(0., int(i)) for i in sources[np.diff(start)[sources] > 0]]
    heapify(queue)
    while queue:
        d, i = heappop(queue)
        if d > distances[i]:
            continue
        for k in range(start[i], start[i + 1]):
            j = neighbors[k]
            candidate = d + costs[k]
            if candidate <= limit and candidate < distances[j]:
                distances[j] = candidate
                heappush(queue, (candidate, j))
    return distances


def falloff(xyz, edges, center, radius, *, surface=True, inner=0.25,
            allowed=None, seed=None, mirror_volume=False):
    """Return a 0..1 smooth brush field, in the same local units as xyz.

    Surface mode starts at one index or a group of indices, each at distance
    zero. With no explicit seed, snap to the closest vertex within the radius.
    Never jump to the next sheet if that hit is protected. Volume mode uses
    true Euclidean distance from center, so opposing sides can move together.
    Mirrored volume is the union of two brush footprints, both clipped to
    the caller's domain. It does not require matching vertices on the two sides.
    'allowed' is the travel domain. Apply fractional masks once, separately.
    'inner' is the full-strength fraction of radius. At 1 the edge is hard.
    """
    p = _positions(xyz)
    c = _real(center, "center", (3,))
    radius = float(_real(radius, "radius", ()))
    inner = float(_real(inner, "inner", ()))
    if radius <= 0 or not 0 <= inner <= 1:
        raise ValueError("Expected radius > 0 and inner in [0, 1]")
    n = len(p)
    domain = (np.ones(n, dtype=bool) if allowed is None
              else _weights(allowed, n, "allowed") > 0)
    if surface:
        if mirror_volume:
            raise ValueError("Surface brushes require surface seeds")
        if seed is None:
            d = _length(p - c)
            nearest = int(d.argmin())
            if d[nearest] > radius:
                return np.zeros(n)
            sources = np.array([nearest])
        else:
            ids = np.atleast_1d(seed)
            if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
                    or ids.min() < 0 or ids.max() >= n):
                raise ValueError("Expected a valid surface seed or seed list")
            sources = np.unique(ids.astype(np.intp, copy=False))
        sources = sources[domain[sources]]
        if not len(sources):
            return np.zeros(n)
        distance = _surface_distance(p, _edges(edges, n), sources, radius, domain)
    else:
        offset = p - c
        if mirror_volume:
            offset[:,0] = np.abs(p[:,0]) - abs(c[0])
        distance = _length(offset)
    if inner == 1:
        return ((distance <= radius) & domain).astype(float)
    weights = np.zeros(n)
    hit = domain & (distance < radius)
    # Quintic smootherstep has no slope or curvature jump at either join.
    t = np.clip((1. - distance[hit] / radius) / (1. - inner), 0., 1.)
    weights[hit] = np.clip(t*t*t*(10. + t*(6.*t - 15.)), 0., 1.)
    return weights


def _smooth(p, edges, w, iterations, *, lam=0.5):
    """Damped uniform Laplacian, with protected neighbors anchoring the moving patch."""
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    lam = float(_real(lam, "lam", ()))
    if not (0. < lam <= 1.):
        raise ValueError("lam 必须在 (0, 1] 范围内")
    u, v = _edges(edges, len(p)).T
    src, dst = np.r_[u, v], np.r_[v, u]
    keep = (w[src] > 0) & (src != dst)
    src, dst = src[keep], dst[keep]
    degree = np.bincount(src, minlength=len(p))
    active = degree > 0
    out = p.copy()
    if not active.any():
        return out
    step = lam * w[active] / degree[active]
    for _ in range(iterations):
        for axis in range(3):
            q = out[:, axis]
            total = np.bincount(src, q[dst] - q[src], minlength=len(p))
            q[active] += total[active] * step
    return out


def _unit_normals(normals, shape, active):
    direction = _real(normals, "normals", shape)
    lengths = _length(direction[active])
    if (lengths == 0).any():
        raise ValueError("当前平滑或充气模式需要可编辑区域存在非零法线")
    unit = np.zeros_like(direction)
    unit[active] = direction[active] / lengths[:, None]
    return unit


def _cotangent_edge_weights(p, edges, faces):
    """Positive clamped cotangent weights per edge from polygon fan triangles."""
    n = len(p)
    e = _edges(edges, n)
    if not len(e):
        return np.empty(0, dtype=np.float64)
    u, v = e.T
    lo, hi = np.minimum(u, v), np.maximum(u, v)
    edge_keys = lo.astype(np.int64) * n + hi.astype(np.int64)
    order = np.argsort(edge_keys)
    sorted_keys = edge_keys[order]
    weights = np.zeros(len(e), dtype=np.float64)
    topology, starts = faces
    topology = np.asarray(topology, dtype=np.intp)
    starts = np.asarray(starts, dtype=np.intp)
    counts = np.diff(np.r_[starts, len(topology)])
    # Fan-triangulate each face (exact for triangles and quads, robust for n-gons).
    tri_a, tri_b, tri_c = [], [], []
    for k in np.unique(counts):
        if k < 3:
            continue
        f_idx = np.flatnonzero(counts == k)
        s = starts[f_idx]
        v0 = topology[s]
        for j in range(1, k - 1):
            tri_a.append(v0)
            tri_b.append(topology[s + j])
            tri_c.append(topology[s + j + 1])
    if not tri_a:
        return 1. / np.maximum(_length(p[u] - p[v]), 1e-6)
    ia = np.concatenate(tri_a)
    ib = np.concatenate(tri_b)
    ic = np.concatenate(tri_c)
    for (p0, p1, opp) in ((ia, ib, ic), (ib, ic, ia), (ic, ia, ib)):
        e1 = p[p0] - p[opp]
        e2 = p[p1] - p[opp]
        cross_norm = _length(np.cross(e1, e2))
        dot = np.einsum("ij,ij->i", e1, e2)
        cot = np.where(cross_norm > 1e-12, np.clip(dot / np.maximum(cross_norm, 1e-12), 0., 1e4), 0.)
        k_lo, k_hi = np.minimum(p0, p1), np.maximum(p0, p1)
        q_keys = k_lo.astype(np.int64) * n + k_hi.astype(np.int64)
        pos = np.searchsorted(sorted_keys, q_keys)
        hit = (pos < len(sorted_keys)) & (sorted_keys[np.minimum(pos, len(sorted_keys) - 1)] == q_keys)
        if hit.any():
            np.add.at(weights, order[pos[hit]], 0.5 * cot[hit])
    fallback = 1. / np.maximum(_length(p[u] - p[v]), 1e-6)
    return np.where(weights > 1e-8, weights, 1e-6 * fallback)


def _smooth_mode(p, edges, normals, w, spec, *, reference=None, faces=None):
    """Multi-mode smooth: uniform, taubin, tangential, delta_diffuse, inverse_length, cotangent."""
    mode = spec.get("mode", "uniform")
    if mode not in ("uniform", "taubin", "tangential", "delta_diffuse", "inverse_length", "cotangent"):
        raise ValueError("不支持的平滑模式，可选 uniform / taubin / tangential / delta_diffuse / inverse_length / cotangent")
    iterations = spec.get("iterations", 3)
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    preserve_volume = spec.get("preserve_volume", False)
    if not isinstance(preserve_volume, (bool, np.bool_)):
        raise ValueError("preserve_volume 必须是布尔值")

    n = len(p)
    e = _edges(edges, n)
    if not len(e):
        return p.copy()
    u, v = e.T
    src, dst = np.r_[u, v], np.r_[v, u]
    keep = (w[src] > 0) & (src != dst)
    if not keep.any():
        return p.copy()

    if mode == "uniform":
        lam = spec.get("lam", 0.5)
        out = _smooth(p, e, w, iterations, lam=lam)
    elif mode == "taubin":
        lam = float(_real(spec.get("lam", 0.5), "lam", ()))
        mu = float(_real(spec.get("mu", -0.53), "mu", ()))
        if not (0. < lam <= 0.65) or not (-0.7 <= mu < -lam):
            raise ValueError("taubin 参数须满足 0 < lam <= 0.65 且 -0.7 <= mu < -lam")
        s_idx, d_idx = src[keep], dst[keep]
        degree = np.bincount(s_idx, minlength=n)
        active = degree > 0
        out = p.copy()
        step_pos = lam * w[active] / degree[active]
        step_neg = mu * w[active] / degree[active]
        for _ in range(iterations):
            for step in (step_pos, step_neg):
                for axis in range(3):
                    q = out[:, axis]
                    total = np.bincount(s_idx, q[d_idx] - q[s_idx], minlength=n)
                    q[active] += total[active] * step
    elif mode == "tangential":
        lam = float(_real(spec.get("lam", 0.5), "lam", ()))
        if not (0. < lam <= 1.):
            raise ValueError("lam 必须在 (0, 1] 范围内")
        s_idx, d_idx = src[keep], dst[keep]
        degree = np.bincount(s_idx, minlength=n)
        active = degree > 0
        unit_n = _unit_normals(normals, p.shape, active)
        out = p.copy()
        inv_deg = 1. / degree[active]
        gain = (lam * w[active])[:, None]
        for _ in range(iterations):
            lap = np.empty((int(active.sum()), 3), dtype=np.float64)
            for axis in range(3):
                q = out[:, axis]
                lap[:, axis] = np.bincount(s_idx, q[d_idx] - q[s_idx], minlength=n)[active] * inv_deg
            dot_n = np.einsum("ij,ij->i", lap, unit_n[active])[:, None]
            lap_t = lap - dot_n * unit_n[active]
            out[active] += gain * lap_t
    elif mode == "delta_diffuse":
        if reference is None:
            raise ValueError("delta_diffuse 模式需要未变形参考基面（reference）")
        ref = _real(reference, "reference", p.shape)
        lam = float(_real(spec.get("lam", 0.35), "lam", ()))
        if not (0. < lam <= 0.5):
            raise ValueError("delta_diffuse 的 lam 须在 (0, 0.5] 范围内以保证单调正扩散无震荡")
        s_idx, d_idx = src[keep], dst[keep]
        degree = np.bincount(s_idx, minlength=n)
        active = degree > 0
        d_orig = p - ref
        d = d_orig.copy()
        step = lam * w[active] / degree[active]
        for _ in range(iterations):
            for axis in range(3):
                q = d[:, axis]
                total = np.bincount(s_idx, q[d_idx] - q[s_idx], minlength=n)
                q[active] += total[active] * step
        if preserve_volume and active.any():
            wa = w[active]
            w_sum = float(wa.sum())
            if w_sum > 0:
                rms0 = float(np.sqrt(np.sum(wa * np.sum(d_orig[active] ** 2, axis=1)) / w_sum))
                rms1 = float(np.sqrt(np.sum(wa * np.sum(d[active] ** 2, axis=1)) / w_sum))
                if rms1 > 1e-12 and rms0 > rms1:
                    gain = min(rms0 / rms1, 1.25)
                    d[active] *= (1. + (gain - 1.) * wa)[:, None]
        out = ref + d
        return out
    else:
        # inverse_length or cotangent weighted strictly convex smoothing
        lam = float(_real(spec.get("lam", 0.5), "lam", ()))
        if not (0. < lam <= 1.):
            raise ValueError("lam 必须在 (0, 1] 范围内")
        if mode == "cotangent" and faces is not None:
            ew = _cotangent_edge_weights(p, e, faces)
        else:
            ew = 1. / np.maximum(_length(p[u] - p[v]), 1e-6)
        ew_dir = np.r_[ew, ew][keep]
        s_idx, d_idx = src[keep], dst[keep]
        w_sum = np.bincount(s_idx, weights=ew_dir, minlength=n)
        active = w_sum > 0
        out = p.copy()
        step = lam * w[active] / w_sum[active]
        for _ in range(iterations):
            for axis in range(3):
                q = out[:, axis]
                total = np.bincount(s_idx, weights=ew_dir * (q[d_idx] - q[s_idx]), minlength=n)
                q[active] += total[active] * step

    if preserve_volume:
        active_w = w > 0
        if active_w.any():
            unit_n = _unit_normals(normals, p.shape, active_w)
            dn = np.einsum("ij,ij->i", out[active_w] - p[active_w], unit_n[active_w])
            wa = w[active_w]
            w_sum = float(wa.sum())
            if w_sum > 0:
                mean_dn = float(np.sum(wa * dn) / w_sum)
                if mean_dn < 0.:
                    out[active_w] -= (mean_dn * wa)[:, None] * unit_n[active_w]
    return out


def _rigid_components(n, edges, mask):
    """Split a boolean vertex mask into edge-connected component index arrays."""
    idx = np.flatnonzero(mask)
    if not idx.size:
        return []
    root = np.arange(n, dtype=np.intp)
    if len(edges):
        u, v = edges.T
        keep = mask[u] & mask[v]
        a, b = u[keep], v[keep]
        while a.size:
            a, b = root[a], root[b]
            diff = a != b
            a, b = a[diff], b[diff]
            if not a.size:
                break
            np.minimum.at(root, np.maximum(a, b), np.minimum(a, b))
            while True:
                shorter = root[root]
                if np.array_equal(shorter, root):
                    break
                root = shorter
    roots = root[idx]
    order = np.argsort(roots, kind="stable")
    sorted_roots = roots[order]
    sorted_idx = idx[order]
    splits = np.flatnonzero(np.diff(sorted_roots)) + 1
    return np.split(sorted_idx, splits)


def _apply_rigid_follow(p, q_macro, edges, rigid_mask, *, blend_rings=2, rotate=True, hard_lock=None):
    """Keep marked fine landmark patches rigid (translate + local surface rotation,
    zero scaling/flattening) with C2 quintic transition blending into q_macro.
    """
    n = len(p)
    rmask = _weights(rigid_mask, n, "rigid_follow") > 0.
    if not isinstance(blend_rings, (int, np.integer)) or isinstance(blend_rings, bool) or blend_rings < 0:
        raise ValueError("rigid_blend 必须为非负整数")
    if not isinstance(rotate, (bool, np.bool_)):
        raise ValueError("rigid_rotate 必须是布尔值")
    if hard_lock is not None:
        lock = _weights(hard_lock, n, "hard_lock") > 0.
    else:
        lock = np.zeros(n, dtype=bool)
    rmask = rmask & ~lock
    if not rmask.any():
        return q_macro

    if len(edges):
        pairs_e = edges.ravel()
        order_e = np.argsort(pairs_e, kind="stable")
        adj_start = np.r_[0, np.cumsum(np.bincount(pairs_e, minlength=n))]
        adj_nbr = pairs_e[order_e ^ 1]
    else:
        adj_start = np.zeros(n + 1, dtype=np.intp)
        adj_nbr = np.empty(0, dtype=np.intp)

    def _ring_neighbors(verts, visited):
        chunks = []
        for i in verts:
            s0, s1 = adj_start[i], adj_start[i + 1]
            if s0 < s1:
                nb = adj_nbr[s0:s1]
                fresh = nb[~visited[nb]]
                if fresh.size:
                    chunks.append(fresh)
        if not chunks:
            return np.empty(0, dtype=np.intp)
        return np.unique(np.concatenate(chunks))

    out = q_macro.copy()
    blend_num = np.zeros_like(p)
    blend_den = np.zeros(n, dtype=np.float64)

    for comp in _rigid_components(n, edges, rmask):
        visited = rmask.copy()
        ring1 = _ring_neighbors(comp, visited)
        anchor = ring1 if ring1.size else comp
        if np.array_equal(q_macro[anchor], p[anchor]) and np.array_equal(q_macro[comp], p[comp]):
            continue
        b0 = p[anchor].mean(axis=0)
        b1 = q_macro[anchor].mean(axis=0)
        rot = np.eye(3, dtype=np.float64)
        if rotate and len(anchor) >= 3:
            x_rel = p[anchor] - b0
            y_rel = q_macro[anchor] - b1
            sx = float(np.sqrt(np.mean(np.sum(x_rel * x_rel, axis=1))))
            sy = float(np.sqrt(np.mean(np.sum(y_rel * y_rel, axis=1))))
            if sx > 1e-12 and sy > 1e-12:
                cov = (x_rel / sx).T @ (y_rel / sy)
                u_mat, s_val, vt_mat = np.linalg.svd(cov)
                if s_val[0] > 1e-12 and s_val[1] > 1e-6 * s_val[0]:
                    rot = vt_mat.T @ u_mat.T
                    if np.linalg.det(rot) < 0.:
                        vt_mat[-1] *= -1.
                        rot = vt_mat.T @ u_mat.T
        out[comp] = b1 + (p[comp] - b0) @ rot.T
        if blend_rings > 0 and ring1.size:
            frontier = ring1
            for dist in range(1, int(blend_rings) + 1):
                if not frontier.size:
                    break
                visited[frontier] = True
                free_f = frontier[~lock[frontier]]
                if free_f.size:
                    t = 1. - dist / (blend_rings + 1.)
                    alpha = t * t * t * (10. + t * (6. * t - 15.))
                    q_rig = b1 + (p[free_f] - b0) @ rot.T
                    blend_num[free_f] += alpha * q_rig
                    blend_den[free_f] += alpha
                if dist < blend_rings:
                    frontier = _ring_neighbors(frontier, visited)

    blended = (blend_den > 0.) & ~rmask & ~lock
    if blended.any():
        a_tot = np.minimum(blend_den[blended], 1.)
        q_rig_avg = blend_num[blended] / blend_den[blended, None]
        out[blended] = a_tot[:, None] * q_rig_avg + (1. - a_tot[:, None]) * q_macro[blended]
    return out


def deform(xyz, edges, normals, influence, spec, *, reference=None, pairs=None, faces=None,
           rigid_follow=None, hard_lock=None):
    """Compute new coordinates without modifying the source.

    Use 'grab' + delta, 'scale' + factors (1 = unchanged), 'inflate' +
    distance, 'smooth' + iterations, or 'twist' + axis and angle in radians.
    Strength is absolute relative to the input cage. The caller supplies the
    final bilateral weights. mirror_x reflects the brush, never the existing
    shape. A zero-X center denotes a shared axial pivot and +X driving side.
    Set side_center=True with mirror_x to scale or twist each half around the
    weighted centroid of |X|, keeping paired organs from pulling apart.
    Pass rigid_follow (per-vertex mask) to keep fine landmarks (e.g. nipples,
    navel) scale-preserving and rigidly tracking the local deformed surface.
    Set guard_midline=True or midline_clearance>0 to enforce the non-crossing
    X=0 barrier even on non-mirrored single-sided edits.
    """
    p = _positions(xyz)
    w = _weights(influence, len(p), "influence")
    active = w > 0
    if not active.any():
        raise ValueError("No editable surface under the current mask")
    strength = float(_real(spec.get("strength", 1.), "strength", ()))
    mirror = spec.get("mirror_x", False)
    if not isinstance(mirror, (bool, np.bool_)):
        raise ValueError("mirror_x must be boolean")
    side_center = spec.get("side_center", False)
    if not isinstance(side_center, (bool, np.bool_)):
        raise ValueError("side_center must be boolean")
    guard_midline = spec.get("guard_midline", False)
    if not isinstance(guard_midline, (bool, np.bool_)):
        raise ValueError("guard_midline 必须是布尔值")
    clearance = float(_real(spec.get("midline_clearance", 0.), "midline_clearance", ()))
    if clearance < 0:
        raise ValueError("midline_clearance 必须非负")
    span = float(np.abs(p[:, 0]).max()) if len(p) else 0.
    default_tol = max(1e-5 * span, 4. * np.finfo(np.float32).eps * span)
    seam_tol = float(_real(spec.get("seam_tol", default_tol), "seam_tol", ()))
    if seam_tol < 0:
        raise ValueError("seam_tol 必须非负")
    enforce_midline = bool(mirror or guard_midline or clearance > 0.)
    seam_full = np.abs(p[:, 0]) <= seam_tol
    seam = seam_full[active]
    kind = spec.get("kind")
    point = p[active]
    amount = w[active, None] * strength
    center = None if spec.get("center") is None else _real(spec["center"], "center", (3,))
    if side_center and center is not None:
        raise ValueError("请不要同时指定 center 和 side_center")
    if kind == "smooth":
        smoothed = _smooth_mode(p, edges, normals, w, spec, reference=reference, faces=faces)
        full_delta = (smoothed - p) * strength
        symmetrize = spec.get("symmetrize", False)
        if not isinstance(symmetrize, (bool, np.bool_)):
            raise ValueError("symmetrize 必须是布尔值")
        if mirror and symmetrize and pairs is not None:
            pair = np.asarray(pairs, dtype=np.intp)
            if pair.shape != (len(p),):
                raise ValueError("对称配对数组长度与网格不符")
            valid = (pair >= 0) & (pair != np.arange(len(p))) & active & active[np.maximum(pair, 0)]
            if valid.any():
                mate_d = full_delta[pair[valid]].copy()
                mate_d[:, 0] *= -1.
                full_delta[valid] = 0.5 * (full_delta[valid] + mate_d)
        delta = full_delta[active]
    elif kind == "inflate":
        direction = _real(normals, "normals", p.shape)[active]
        lengths = _length(direction)
        if (lengths == 0).any():
            raise ValueError("Inflate requires nonzero normals on editable surfaces")
        distance = float(_real(spec.get("distance"), "distance", ()))
        delta = amount * distance * (direction / lengths[:, None])
    elif kind == "grab":
        # Dragging is the hot path. No pivot average or radial copy needed.
        delta = amount * _real(spec.get("delta"), "delta", (3,))
        if mirror:
            opposite = point[:, 0] > 0 if center is not None and center[0] < 0 else point[:, 0] < 0
            delta[opposite, 0] *= -1
    else:
        # Reflect into the driving half-space, then reflect *displacement*
        # back. This also gives the correct handedness for a mirrored twist.
        if center is None:
            if mirror and side_center and (~seam).any():
                # Mirror onto +X so paired lobes scale around their own center.
                abs_point = point[~seam].copy()
                abs_point[:, 0] = np.abs(abs_point[:, 0])
                center = np.average(abs_point, axis=0, weights=w[active][~seam])
            else:
                center = np.average(point, axis=0, weights=w[active])
                if mirror:
                    center[0] = 0.
        radial = point - center
        if mirror:
            opposite = point[:, 0] > 0 if center[0] < 0 else point[:, 0] < 0
            radial[opposite, 0] = -point[opposite, 0] - center[0]
        if kind == "scale":
            factors = _real(spec.get("factors"), "factors", (3,))
            if (factors <= 0).any():
                raise ValueError("缩放倍率必须大于零")
            change = amount * (factors - 1.)
            if (change <= -1).any():
                raise ValueError("该强度会压扁或翻转表面，请降低强度")
            delta = radial * change
        elif kind == "twist":
            axis = _real(spec.get("axis", (0., 0., 1.)), "axis", (3,))
            size = _length(axis)
            if size == 0:
                raise ValueError("Twist requires a nonzero axis")
            axis = axis / size
            theta = amount * float(_real(spec.get("angle"), "angle", ()))
            tangent = np.cross(axis, radial)
            delta = tangent * np.sin(theta) + np.cross(axis, tangent) * (2. * np.sin(theta/2.)**2)
        else:
            raise ValueError(f"Unknown sculpt brush: {kind}")
        if mirror:
            delta[opposite, 0] *= -1
    out = p.copy()
    out[active] += delta
    if rigid_follow is not None:
        out = _apply_rigid_follow(
            p, out, _edges(edges, len(p)), rigid_follow,
            blend_rings=spec.get("rigid_blend", 2),
            rotate=spec.get("rigid_rotate", True),
            hard_lock=hard_lock,
        )
    if enforce_midline:
        moved = np.any(out != p, axis=1)
        if moved.any():
            sm = moved & seam_full
            if sm.any():
                out[sm, 0] = p[sm, 0]
            pos = moved & (~seam_full) & (p[:, 0] > 0.)
            neg = moved & (~seam_full) & (p[:, 0] < 0.)
            if pos.any():
                floor_pos = np.minimum(p[pos, 0], clearance) if clearance > 0. else 0.
                cross_pos = out[pos, 0] < floor_pos
                if np.any(cross_pos):
                    idx = np.flatnonzero(pos)[cross_pos]
                    lim = floor_pos[cross_pos] if isinstance(floor_pos, np.ndarray) else floor_pos
                    out[idx, 0] = lim
            if neg.any():
                ceil_neg = -np.minimum(-p[neg, 0], clearance) if clearance > 0. else 0.
                cross_neg = out[neg, 0] > ceil_neg
                if np.any(cross_neg):
                    idx = np.flatnonzero(neg)[cross_neg]
                    lim = ceil_neg[cross_neg] if isinstance(ceil_neg, np.ndarray) else ceil_neg
                    out[idx, 0] = lim
    if not np.isfinite(out).all():
        raise ValueError("Sculpt result exceeds coordinate precision")
    return out
