"""Read-only comparison of two f32 positions on one fixed Blender loop triangulation.

The caller checks mesh identity, correspondence, unit scale and transform first.
This checks endpoints, not swept volumes, evaluated modifiers or dynamic retessellation.
Touches count as intersections, except the shared point or edge itself. Exact
incident tests use the original geometric correspondence, including UV duplicates.
"""
from time import perf_counter

import numpy as np


_PAIR_LIMIT = 100_000  # per endpoint, after closed AABB + adjacency tests
_ADJACENT_LIMIT = 400_000
_BOX_LIMIT = 64_000_000  # per endpoint, after hierarchical pruning
_SAMPLES = 64


def _sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _dot(a, b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


def _integer_points(points):
    ratios = [float(x).as_integer_ratio() for x in points.flat]
    denominator = max(q for _, q in ratios)  # all are powers of two
    coords = [p*(denominator//q) for p, q in ratios]
    return [tuple(coords[i:i+3]) for i in range(0, 18, 3)]


def incident_contact(points, shared):
    """Whether closed triangles meet outside their declared common simplex.

    With one common point, a second intersection exists exactly when both
    cones contain a common nonzero ray. Use integer determinants, including
    coplanar and collinear cases. No clipping tolerance at a tiny shared corner.
    """
    v = _integer_points(points)
    left, right = set(v[:3]), set(v[3:])
    common = left & right
    if len(left) != 3 or len(right) != 3:
        return None
    if len(common) < shared:
        return _contact(points)  # separately reported split UV seam
    if len(common) > shared or len(common) == 3:
        return True
    origin = min(common)
    if shared == 2:
        edge = _sub(max(common), origin)
        u = _cross(edge, _sub(next(iter(left-common)), origin))
        w = _cross(edge, _sub(next(iter(right-common)), origin))
        if not any(u) or not any(w):
            return None
        return not any(_cross(u, w)) and _dot(u, w) > 0
    a, b = (_sub(p, origin) for p in left-common)
    c, d = (_sub(p, origin) for p in right-common)
    n, m = _cross(a, b), _cross(c, d)
    if not any(n) or not any(m):
        return None
    def cone(ray, x, y, normal):
        return (_dot(_cross(x, ray), normal), _dot(_cross(ray, y), normal))
    direction = _cross(n, m)
    if any(direction):
        signs = cone(direction, a, b, n) + cone(direction, c, d, m)
        return min(signs) >= 0 or max(signs) <= 0
    return any(min(cone(r, a, b, n)) >= 0 for r in (c, d)) or any(
        min(cone(r, c, d, m)) >= 0 for r in (a, b))


def _contact(points):
    """Closed triangle SAT with exact integer projections of the six binary points."""
    v = _integer_points(points)
    a, b = v[:3], v[3:]
    u = [_sub(a[i], a[i-1]) for i in range(3)]
    w = [_sub(b[i], b[i-1]) for i in range(3)]
    n, m = _cross(u[0], u[1]), _cross(w[0], w[1])
    if not any(n) or not any(m):
        return None

    def separated(axis):
        x = [_dot(t, axis) for t in a]
        y = [_dot(t, axis) for t in b]
        return max(x) < min(y) or max(y) < min(x)

    if separated(n) or separated(m):
        return False
    if not any(_cross(n, m)):
        # Coplanar triangles also need in-plane separating axes.
        return not any(separated(_cross(n, edge)) for edge in u+w)
    return not any(separated(_cross(i, j)) for i in u for j in w)


def _read(collection, field, width=1):
    values = np.empty(len(collection)*width, np.int32)
    if values.size:
        collection.foreach_get(field, values)
    return values.reshape(-1, width) if width > 1 else values


def _blocks(count, block):
    for i in range(0, count, block):
        yield i, min(i+block, count)


def _weld(before, after):
    # Lexicographic numeric equality coalesces -0.0 and +0.0 without hashing.
    order = np.lexsort(before.T).astype(np.int32)
    sorted_points = before[order]
    first = np.r_[True, np.any(sorted_points[1:] != sorted_points[:-1], axis=1)]
    starts = np.maximum.accumulate(np.where(first, np.arange(len(order), dtype=np.int32), -1))
    labels = np.empty_like(order)
    labels[order] = order[starts]
    duplicates = order[~first]
    apart = np.any(after[duplicates] != after[labels[duplicates]], axis=1)
    return labels, np.unique(labels[duplicates[apart]]), int(duplicates.size)


def _bounds(points, indices):
    vertices = points[indices]
    return vertices.min(1), vertices.max(1)


def _tree(lo, hi, ids):
    """Binary hierarchy of affected triangles only, with bounded vectorized leaves."""
    bounds = lo[ids].min(0), hi[ids].max(0)
    if len(ids) <= 16:
        return bounds, ids, ()
    axis = int(np.argmax(bounds[1].astype(float)-bounds[0]))
    center = lo[ids, axis].astype(float) + hi[ids, axis]
    mid = len(ids)//2
    order = ids[np.argpartition(center, mid)]
    return bounds, None, (_tree(lo, hi, order[:mid]), _tree(lo, hi, order[mid:]))


def _scan(points, tris, affected, incident, labels, block):
    started = perf_counter()
    hits = set()
    info = dict(triangles_covered=0, blocks=0, leaf_box_tests=0, tested=0,
                crossing_blocks_tested=0, incident_tested=0, incident_contacts=0,
                unresolved_degenerate=0, reason=None)
    lo, hi = _bounds(points, tris[affected])
    tree = _tree(lo, hi, np.arange(len(affected), dtype=np.int32))

    def visit(node, ids):
        (low, high), subset, children = node
        ids = ids[np.all(right[ids] >= low, axis=1) & np.all(left[ids] <= high, axis=1)]
        if not ids.size:
            return
        if children:
            for child in children:
                visit(child, ids)
            return
        # Bound temporary arrays even on dense or pathological input.
        for i, j in _blocks(len(ids), 4096):
            group = ids[i:j]
            info['leaf_box_tests'] += len(subset)*len(group)
            if info['leaf_box_tests'] > _BOX_LIMIT:
                raise OverflowError('leaf_box_budget')
            a, b = np.nonzero(np.all(lo[subset, None] <= right[group], axis=2) &
                              np.all(hi[subset, None] >= left[group], axis=2))
            if not a.size:
                continue
            x, y = affected[subset[a]], group[b]+start
            keep = (~incident[y]) | (x < y)
            x, y = x[keep], y[keep]
            shared = np.sum(np.any(labels[tris[x]][:, :, None] == labels[tris[y]][:, None, :],
                                   axis=2), axis=1)
            for u, v, same in zip(x, y, shared):
                u, v = int(u), int(v)
                info['crossing_blocks_tested'] += int(u//block != v//block)
                coords = points[tris[[u, v]]]
                if same:
                    if info['incident_tested'] >= _ADJACENT_LIMIT:
                        raise OverflowError('incident_pair_budget')
                    info['incident_tested'] += 1
                    hit = incident_contact(coords, int(same))
                    info['incident_contacts'] += int(hit is True)
                else:
                    if info['tested'] >= _PAIR_LIMIT:
                        raise OverflowError('exact_pair_budget')
                    info['tested'] += 1
                    hit = _contact(coords)
                if hit is None:
                    info['unresolved_degenerate'] += 1
                elif hit:
                    hits.add((min(u, v), max(u, v)))

    try:
        for start, stop in _blocks(len(tris), block):
            left, right = _bounds(points, tris[start:stop])
            visit(tree, np.arange(stop-start, dtype=np.int32))
            info['triangles_covered'] += stop-start
            info['blocks'] += 1
    except OverflowError as exc:
        info['reason'] = str(exc)
    info['seconds'] = perf_counter()-started
    return hits, info


def _normals(points, triangles, linear):
    p = points[triangles].astype(float)
    a = (p[:, 1]-p[:, 0]) @ linear.T
    b = (p[:, 2]-p[:, 0]) @ linear.T
    normal = np.cross(a, b)
    size = np.linalg.norm(normal, axis=1)
    invalid = size <= 1e-13*np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
    return normal, invalid


def compare(mesh, before, after, allowed, matrix_world, *, mm_per_unit=1000.0, block=65536):
    """Return JSON-safe counts, sorted point IDs and bounded evidence. Check complete first.

    flips and degenerate count incident loop triangles (normal dot <= 0 excluding
    degenerate triangles, and post-edit zero/near-zero area respectively). Seam
    count is original coincident groups separated, not the number of replicas.
    Intersection counts are distinct loop triangle pairs. No claim about remote
    old defects or geometry outside the supplied mesh.
    """
    started = perf_counter()
    n = len(mesh.vertices)
    before, after = (np.asarray(a, dtype=np.float32) for a in (before, after))
    matrix = np.asarray(matrix_world, dtype=float)
    if not n or before.shape != (n, 3) or after.shape != (n, 3):
        raise ValueError('Expected two nonempty Nx3 arrays matching mesh.vertices')
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError('Nonfinite f32 position')
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.array_equal(matrix[3], [0, 0, 0, 1]):
        raise ValueError('Expected a finite affine matrix_world')
    linear = matrix[:3, :3]
    if np.linalg.cond(linear) > 1e12 or not np.isfinite(mm_per_unit) or mm_per_unit <= 0:
        raise ValueError('Unusable world transform or scale')
    if type(block) is not int or not 1 <= block <= 1_048_576:
        raise ValueError('block must be an integer in [1, 1048576]')
    ids = np.asarray(allowed)
    if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= n)):
        raise ValueError('Expected allowed vertex indices')
    permit = np.zeros(n, bool)
    permit[ids.astype(np.intp)] = True
    moved = np.empty(n, bool)
    maximum = 0.0
    for start, stop in _blocks(n, block):
        a, b = before[start:stop], after[start:stop]
        moved[start:stop] = np.any(a != b, axis=1)
        distance = np.linalg.norm((b.astype(float)-a) @ linear.T, axis=1)
        maximum = max(maximum, float(distance.max())*float(mm_per_unit))
    if not np.isfinite(maximum):
        raise ValueError('Nonfinite displacement')
    mesh.calc_loop_triangles()
    tris = _read(mesh.loop_triangles, 'vertices', 3)
    polygons = _read(mesh.loop_triangles, 'polygon_index')
    incident = np.empty(len(tris), bool)
    for start, stop in _blocks(len(tris), block):
        incident[start:stop] = np.any(moved[tris[start:stop]], axis=1)
    affected = np.flatnonzero(incident).astype(np.int32)
    faces = np.unique(polygons[affected])
    reasons = []
    if len(tris) != len(mesh.loops)-2*len(mesh.polygons):
        reasons.append('incomplete_tessellation')
    labels, split, replicas = _weld(before, after)
    if not len(tris):
        reasons.append('no_surface_triangles')
    out = dict(moved=np.flatnonzero(moved).tolist(), outside=np.flatnonzero(moved & ~permit).tolist(),
               maximum_mm=maximum, block=block, vertices=n, vertex_blocks=(n+block-1)//block,
               triangles=len(tris), triangle_blocks=(len(tris)+block-1)//block,
               affected_triangles=len(affected), affected_faces=len(faces), face_sample=faces[:_SAMPLES].tolist(),
               split_seams=len(split), split_representatives=split[:_SAMPLES].tolist(),
               duplicate_points=replicas, flips=0, degenerate=0, old_degenerate=0, new_degenerate=0,
               flip_sample=[], degenerate_sample=[], old_degenerate_sample=[],
               old_intersections=0, new_intersections=0, removed_intersections=0,
               old_pairs=[], new_pairs=[], removed_pairs=[], new_cross_block=0,
               scope='Fixed loop triangles at endpoints. Changed triangles vs entire mesh, excluding only '
                     'shared points and edges themselves. No swept or remote-only self-intersection test.',
               budgets=dict(leaf_boxes=_BOX_LIMIT, exact_pairs=_PAIR_LIMIT,
                            incident_pairs=_ADJACENT_LIMIT, sample_limit=_SAMPLES),
               incomplete_reasons=reasons, scans={})
    for start, stop in _blocks(len(affected), block):
        ix = affected[start:stop]
        x, old = _normals(before, tris[ix], linear)
        y, new = _normals(after, tris[ix], linear)
        reversed_mask = (np.sum(x*y, axis=1) <= 0) & ~old & ~new
        out['new_degenerate'] += int((new & ~old).sum())
        for name, sample, mask in [('flips', 'flip_sample', reversed_mask),
                                   ('degenerate', 'degenerate_sample', new),
                                   ('old_degenerate', 'old_degenerate_sample', old)]:
            out[name] += int(mask.sum())
            out[sample].extend(ix[mask][:_SAMPLES-len(out[sample])].tolist())
    if out['old_degenerate'] or out['degenerate']:
        reasons.append('degenerate_incident_triangle')
    if len(affected):
        pairs = []
        for name, points in [('before', before), ('after', after)]:
            hits, stats = _scan(points, tris, affected, incident, labels, block)
            pairs.append(hits)
            out['scans'][name] = stats
            if stats['reason']:
                reasons.append(name+':'+stats['reason'])
            if stats['unresolved_degenerate']:
                reasons.append(name+':degenerate_pair')
        old, current = pairs
        out['old_intersections'] = len(old)
        out['old_pairs'] = [list(pair) for pair in sorted(old)[:_SAMPLES]]
        out['post_intersections'] = len(current)
        out['post_pairs'] = [list(pair) for pair in sorted(current)[:_SAMPLES]]
        if not reasons:
            for name, delta in [('new', current-old), ('removed', old-current)]:
                out[name+'_intersections'] = len(delta)
                out[name+'_pairs'] = [list(pair) for pair in sorted(delta)[:_SAMPLES]]
            out['new_cross_block'] = sum(a//block != b//block for a, b in current-old)
    else:
        out.update(post_intersections=0, post_pairs=[])
    out['complete'] = not reasons
    out['seconds'] = perf_counter()-started
    return out
