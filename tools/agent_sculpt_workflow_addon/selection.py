"""Read-only source-vertex selection. Distances are along mesh edges in world mm.

All source choices start at distance zero. radius_mm includes the constant-weight region;
falloff_mm adds an open, smoothstep transition. A limit is a hard traversal
domain, not a post-filter. max_vertices caps expansion before boundary_mm.
Hidden and nonzero sculpt-mask vertices stay fixed. Selection by mask requires
an actual mask and uses its unmasked complement. No writes or evaluated mesh.
"""
from heapq import heapify, heappop, heappush
from math import isfinite

import bpy
import numpy as np


_FIELDS = {"kind", "indices", "group", "face_set", "radius_mm", "falloff_mm",
           "boundary_mm", "fixed", "limit",
           "bounds_mm", "stop_seams", "stop_sharp", "stop_material", "coincident",
           "max_vertices"}


def _read(items, prop, dtype=np.int32, columns=1):
    data = np.empty(len(items) * columns, dtype=dtype)
    if len(data):
        items.foreach_get(prop, data)
    return data.reshape(-1, columns) if columns > 1 else data


def _number(x, field):
    if type(x) not in (float, int) or abs(x) > 1.e100 or not isfinite(x):
        raise ValueError(f"{field}: expected a finite real number")
    return float(x)


def _indices(vals, n, field):
    if not isinstance(vals, list) or any(type(i) is not int or not 0 <= i < n for i in vals):
        raise ValueError(f"{field}: expected a list of source vertex indices in [0, {n})")
    return np.unique(np.asarray(vals, dtype=np.int32))


def _face_membership(mesh, values):
    """Return one owner per vertex and a mask of vertices with mixed ownership."""
    indices = _read(mesh.loops, "vertex_index")
    per_loop = np.repeat(values, _read(mesh.polygons, "loop_total"))
    owners = np.zeros(len(mesh.vertices), dtype=np.int32)
    mixed = np.zeros(len(owners), bool)
    owners[indices] = per_loop
    mixed[indices[owners[indices] != per_loop]] = True
    return owners, mixed


def _seed_indices(obj, spec, masked, mixed):
    mesh = obj.data
    kind = spec.get("kind")
    if kind not in ("indices", "seeds", "selected", "group", "mask", "face_set"):
        raise ValueError("kind: expected indices, seeds, selected, group, mask or face_set")
    if ("indices" in spec and kind not in ("indices", "seeds")) or (
            "group" in spec and kind != "group") or (
            "face_set" in spec and kind != "face_set"):
        raise ValueError("selection inputs do not match kind")
    if kind in ("indices", "seeds"):
        return _indices(spec.get("indices"), len(mesh.vertices), "indices")
    if kind == "selected":
        return np.flatnonzero(_read(mesh.vertices, "select", bool)).astype(np.int32)
    if kind == "mask":
        if not masked.any():
            raise ValueError("mask requires an existing nonempty .sculpt_mask")
        return np.flatnonzero(~masked).astype(np.int32)
    if kind == "face_set":
        field = spec.get("face_set")
        attr = mesh.attributes.get(".sculpt_face_set")
        if type(field) is not int or not 0 < field <= 2147483647:
            raise ValueError("face_set must be a positive integer")
        if attr is None or attr.domain != "FACE" or attr.data_type != "INT":
            raise ValueError("missing or invalid .sculpt_face_set")
        sets = _read(attr.data, "value")
        owners, boundary = _face_membership(mesh, sets)
        mixed |= boundary
        return np.flatnonzero(owners == field).astype(np.int32)
    name = spec.get("group")
    if not isinstance(name, str) or not name or name not in obj.vertex_groups:
        raise ValueError("group: missing source vertex group")
    group_id = obj.vertex_groups[name].index
    return np.fromiter((v.index for v in mesh.vertices
                        if any(g.group == group_id and g.weight > 0 for g in v.groups)),
                       dtype=np.int32)


def _components(n, edges):
    """Parallel union by decreasing root index; storage scales with arrays, not dicts."""
    roots = np.arange(n, dtype=np.int32)
    if len(edges):
        x, y = edges.T
        while len(x):
            x, y = roots[x], roots[y]
            active = x != y
            if not active.any():
                break
            x, y = x[active], y[active]
            np.minimum.at(roots, np.maximum(x, y), np.minimum(x, y))
            while True:
                new = roots[roots]
                if np.array_equal(new, roots):
                    break
                roots = new
    return roots


def _uv_links(mesh, co, linear, loops, incidence, stats):
    """Conservative virtual links. Reject point contact, ambiguous edge bundles,
    isolated touching edges, same winding, opposed faces and different materials.
    Match coordinates exactly in the source buffer, never round by distance.
    """
    uv = mesh.uv_layers.active
    empty = np.empty((0, 2), dtype=np.int32)
    if uv is None:
        raise ValueError("match_uv requires an active UV layer")
    if not len(loops):
        return empty
    rim = np.flatnonzero(incidence[loops] == 1)
    if not len(rim):
        return empty
    starts = _read(mesh.polygons, "loop_start")
    faces = np.searchsorted(starts, rim, side="right") - 1
    ends = np.append(starts, len(loops))[faces + 1]
    other = np.where(rim + 1 < ends, rim + 1, starts[faces])
    vi = _read(mesh.loops, "vertex_index")
    a, b = vi[rim], vi[other]
    del vi
    verts, remap = np.unique(np.concatenate((a, b)), return_inverse=True)
    _, ids = np.unique(co[verts], axis=0, return_inverse=True)
    u, v = np.split(ids.ravel()[remap.ravel()].astype(np.int64), 2)
    keys = np.minimum(u, v) * len(co) + np.maximum(u, v)
    order = np.argsort(keys)
    _, first, size = np.unique(keys[order], return_index=True, return_counts=True)
    stats["ambiguous_edge_bundles"] = int((size > 2).sum())
    first = first[size == 2]
    i, j = order[first], order[first + 1]
    stats["candidate_uv_edges"] = len(i)
    if not len(i):
        return empty
    mat = _read(mesh.polygons, "material_index")
    valid = ((u[i] != v[i]) & (u[i] == v[j]) & (v[i] == u[j]) &
             (faces[i] != faces[j]) & (mat[faces[i]] == mat[faces[j]]))
    del mat
    normals = _read(mesh.polygons, "normal", np.float32, 3)
    left = normals[faces[i]] @ np.linalg.inv(linear)
    right = normals[faces[j]] @ np.linalg.inv(linear)
    valid &= np.einsum("ij,ij->i", left, right) > 0
    del normals
    coords = _read(uv.data, "uv", np.float32, 2)
    for pos in (rim[i], other[i], rim[j], other[j]):
        valid &= np.isfinite(coords[pos]).all(axis=1)
    valid &= ((coords[rim[i]] != coords[other[j]]).any(axis=1) |
              (coords[other[i]] != coords[rim[j]]).any(axis=1))
    i, j = i[valid], j[valid]
    # Two unrelated sheets can touch along one whole edge. Require independent
    # evidence at an endpoint: an already shared index or a continuing seam.
    x = np.column_stack((a[i], b[j]))
    y = np.column_stack((b[i], a[j]))
    pairs = np.vstack((x, y))
    pairs.sort(axis=1)
    _, rev, count = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    repeated = (count[rev.ravel()] >= 2).reshape(2, -1).any(axis=0)
    supported = repeated | (x[:, 0] == x[:, 1]) | (y[:, 0] == y[:, 1])
    stats["matched_uv_edges"] = int(supported.sum())
    pairs = pairs[np.tile(supported, 2) & (pairs[:, 0] != pairs[:, 1])]
    return np.unique(pairs, axis=0)


def _split_fans(mesh, edges, loops, candidates):
    """Label edge *ends* around a vertex, never the neighboring vertices.

    Each polygon corner joins exactly the previous and next edge ends there.
    Multiple components mean independent fans, even for two closed shells
    where every incident edge has two faces. Include every corner of a tested
    vertex, including faces continuing outside the allowed domain.
    """
    vi = _read(mesh.loops, "vertex_index")
    corners = np.flatnonzero(candidates[vi])
    if not len(corners):
        return np.empty(0, dtype=np.int32)
    owner = vi[corners]
    del vi
    starts = _read(mesh.polygons, "loop_start")
    previous = np.roll(loops, 1)
    previous[starts[:-1]] = loops[starts[1:] - 1]
    previous[starts[-1]] = loops[-1]
    pairs = np.column_stack((previous[corners], loops[corners]))
    del previous, starts, corners
    # A single edge belongs to fans at two different vertices. Give each end
    # its own ID; neighboring shells cannot connect through the far endpoint.
    pairs = 2 * pairs + (edges[pairs, 1] == owner[:, None])
    if pairs.size < len(edges):
        # Compact sparse local queries before union, especially on high-poly inputs.
        unique, local = np.unique(pairs, return_inverse=True)
        pairs = local.reshape(-1, 2).astype(np.int32)
        size = len(unique)
    else:
        size = 2 * len(edges)
    labels = _components(size, pairs)[pairs[:, 0]]
    representative = np.empty(len(candidates), dtype=np.int32)
    representative[owner] = labels
    return np.unique(owner[representative[owner] != labels])


def _topology(mesh, co, linear, edges, fixed, spec, stats, candidates):
    """Blocking edge endpoints prevents jumping to the other fan at a shared vertex."""
    n = len(co)
    barrier = np.zeros(len(edges), bool)
    if spec.get("stop_seams"):
        barrier |= _read(mesh.edges, "use_seam", bool)
    if spec.get("stop_sharp"):
        barrier |= _read(mesh.edges, "use_edge_sharp", bool)
    links = np.empty((0, 2), dtype=np.int32)
    match = spec.get("coincident") == "match_uv"
    if len(mesh.polygons):
        loops = _read(mesh.loops, "edge_index")
        incidence = np.bincount(loops, minlength=len(edges))
        # Use the same graph for exact selections, propagation and component counts.
        stats["loose_edges_ignored"] = int((incidence == 0).sum())
        barrier &= incidence > 0
        barrier |= incidence > 2
        fans = _split_fans(mesh, edges, loops, candidates)
        stats["split_fan_count"] = len(fans)
        fixed[fans] = True
        if spec.get("stop_material"):
            mat = _read(mesh.polygons, "material_index")
            if len(mat) and mat.max() != mat.min():
                fixed |= _face_membership(mesh, mat)[1]
        if match:
            links = _uv_links(mesh, co, linear, loops, incidence, stats)
            if spec.get("stop_seams"):
                fixed[links.ravel()] = True
        fixed[edges[barrier].ravel()] = True
        return edges[incidence > 0] if stats["loose_edges_ignored"] else edges, links
    fixed[edges[barrier].ravel()] = True
    return edges, links


def _distances(point, edges, seeds, radius, falloff, cap):
    """Multi-source Dijkstra on a compact CSR graph. Virtual links have zero length."""
    n = len(point)
    dist = np.full(n, np.inf)
    dist[seeds] = 0.
    if not len(edges) or not (radius or falloff):
        return dist
    ends = edges.ravel()
    ptr = np.empty(n + 1, np.int64)
    ptr[0] = 0
    np.cumsum(np.bincount(ends, minlength=n), out=ptr[1:])
    order = np.argsort(ends, kind="stable")
    neighbors = ends[order ^ 1]
    del order
    frontier = np.zeros(n, bool)
    boundary = np.isfinite(dist[ends]).reshape(-1, 2)
    frontier[edges[boundary[:, 0] != boundary[:, 1]].ravel()] = True
    queue = [(0., int(i)) for i in seeds[frontier[seeds]]]
    heapify(queue)
    limit = _outer_distance(radius, falloff)
    count = len(seeds)
    while queue:
        d, a = heappop(queue)
        if d > dist[a]:
            continue
        nb = neighbors[ptr[a]:ptr[a + 1]]
        nb = nb[dist[nb] > d]
        if not len(nb):
            continue
        vec = point[nb] - point[a]
        lengths = np.sqrt(np.einsum("ij,ij->i", vec, vec))
        for b, value in zip(nb.tolist(), (d + lengths).tolist()):
            if value > limit or (falloff and value >= limit) or value >= dist[b]:
                continue
            if not isfinite(dist[b]):
                count += 1
                if count > cap:
                    raise ValueError("selection exceeds max_vertices")
            dist[b] = value
            heappush(queue, (value, b))
    return dist


def _outer_distance(radius, falloff):
    # Blender stores scale_length and coordinates as float32. Classify a value
    # within one relative float32 epsilon of an end stop as on that stop.
    epsilon = np.finfo(np.float32).eps.item()
    if falloff:
        return radius + falloff - min(falloff * .25, (radius + falloff) * epsilon)
    return radius * (1. + epsilon)


def _inset(point, edges, links, dist, boundary):
    """Shortest path into the preliminary selection from neighboring excluded points.

    Include the length of the first edge from outside. A mesh's physical open rim
    alone is not a reason to shrink a selection. Never bridge two outside points.
    """
    inside = np.isfinite(dist)
    rim = edges[inside[edges[:, 0]] != inside[edges[:, 1]]]
    if not len(rim):
        return np.zeros(len(dist), bool)
    adjacent = np.unique(rim[~inside[rim]])
    inner = edges[inside[edges[:, 0]] & inside[edges[:, 1]]]
    virtual = links[inside[links].all(axis=1)]
    graph = np.vstack((rim, inner, virtual))
    distance = _distances(point, graph, adjacent, boundary, 0., len(point))
    return inside & np.isfinite(distance)


def resolve(obj, spec):
    """Return JSON-compatible source vertex lists. weights aligns with allowed."""
    if (getattr(obj, "type", None) != "MESH" or obj.is_evaluated or
            obj.data.is_editmode or obj.mode != "OBJECT"):
        raise ValueError("selection requires an original mesh in Object Mode")
    if not isinstance(spec, dict) or set(spec) - _FIELDS:
        raise ValueError("unknown selection fields or invalid selection")
    mesh = obj.data
    n = len(mesh.vertices)
    radius = _number(spec.get("radius_mm", 0), "radius_mm")
    falloff = _number(spec.get("falloff_mm", 0), "falloff_mm")
    boundary = _number(spec.get("boundary_mm", 0), "boundary_mm")
    if min(radius, falloff, boundary) < 0:
        raise ValueError("selection distances must be nonnegative")
    cap = spec.get("max_vertices", max(n, 1))
    if type(cap) is not int or cap < 1:
        raise ValueError("max_vertices must be a positive integer")
    for k in ("stop_seams", "stop_sharp", "stop_material"):
        if type(spec.get(k, False)) is not bool:
            raise ValueError(f"{k}: expected boolean")
    if spec.get("coincident", "separate") not in ("separate", "match_uv"):
        raise ValueError("coincident: expected separate or match_uv")
    hidden = _read(mesh.vertices, "hide", bool)
    masked = np.zeros(n, bool)
    sculpt = mesh.attributes.get(".sculpt_mask")
    if sculpt is not None:
        if sculpt.domain != "POINT" or sculpt.data_type != "FLOAT":
            raise ValueError("invalid .sculpt_mask")
        values = _read(sculpt.data, "value", np.float32)
        if not np.isfinite(values).all():
            raise ValueError("non-finite .sculpt_mask")
        masked = values != 0
    mixed = np.zeros(n, bool)
    seeds = _seed_indices(obj, spec, masked, mixed)
    if not len(seeds):
        raise ValueError("empty source selection")
    co = _read(mesh.vertices, "co", np.float32, 3)
    matrix = np.asarray(obj.matrix_world, dtype=float)
    unit = float(np.float32(bpy.context.scene.unit_settings.scale_length * 1000.))
    linear = matrix[:3, :3] * unit
    if (not np.isfinite(matrix).all() or not np.isfinite(co).all() or
            not isfinite(unit) or unit <= 0 or np.linalg.matrix_rank(linear) != 3):
        raise ValueError("invalid mesh positions, world transform or scene unit")
    # Keep translation out of edge lengths for models far from the origin.
    point = co @ linear.T
    domain = np.ones(n, bool)
    if "limit" in spec:
        domain[:] = False
        domain[_indices(spec["limit"], n, "limit")] = True
    if "bounds_mm" in spec:
        bounds = spec["bounds_mm"]
        if not (isinstance(bounds, list) and len(bounds) == 2 and
                all(isinstance(v, list) and len(v) == 3 for v in bounds)):
            raise ValueError("bounds_mm requires two XYZ triples")
        lower, upper = np.array([[_number(x, "bounds_mm") for x in v] for v in bounds])
        if np.any(lower > upper):
            raise ValueError("bounds_mm: minima must not exceed maxima")
        translation = matrix[:3, 3] * unit
        domain &= ((point >= lower - translation) & (point <= upper - translation)).all(axis=1)
    explicit = _indices(spec.get("fixed", []), n, "fixed")
    fixed = hidden | masked | mixed
    fixed[explicit] = True
    total = radius + falloff
    stats = dict(seed_count=len(seeds), candidate_uv_edges=0, matched_uv_edges=0, split_fan_count=0,
                 ambiguous_edge_bundles=0, loose_edges_ignored=0,
                 radius_mm=radius, falloff_mm=falloff, boundary_mm=boundary, unit_mm=unit,
                 hidden_count=int(hidden.sum()), masked_count=int(masked.sum()),
                 face_set_boundary_count=int(mixed.sum()), explicit_fixed_count=len(explicit),
                 boundary_count=0, domain_count=int(domain.sum()),
                 coincident=spec.get("coincident", "separate"))
    edges = _read(mesh.edges, "vertices", np.int32, 2)
    before = int(fixed.sum())
    original_seeds = seeds
    viable = seeds[domain[seeds] & ~fixed[seeds]]
    if not len(viable):
        raise ValueError("no seed inside the permitted, unfrozen region")
    # Only inspect fans within conservative reach. Zero-length virtual links
    # cannot leave this box; exact UV copies share the same positions.
    if total or spec.get("coincident") == "match_uv":
        cloud = point[viable]
        reach = _outer_distance(radius, falloff)
        candidates = domain & ~fixed & ((point >= cloud.min(axis=0) - reach) &
                                       (point <= cloud.max(axis=0) + reach)).all(axis=1)
    else:
        candidates = np.zeros(n, bool)
        candidates[viable] = True
    edges, links = _topology(mesh, co, linear, edges, fixed, spec, stats, candidates)
    stats["topology_fixed_count"] = int(fixed.sum()) - before
    if spec["kind"] == "face_set" and len(links):
        # A shared face-set boundary may be split into two UV chart vertices.
        # Preserve both chart ends rather than letting a zero-cost link cross it.
        target = np.zeros(n, bool)
        target[seeds] = True
        crossing = target[links[:, 0]] != target[links[:, 1]]
        mixed[links[crossing].ravel()] = True
        fixed |= mixed
        stats["face_set_boundary_count"] = int(mixed.sum())
    before = int(fixed.sum())
    if len(links):
        roots = _components(n, links)
        stop = np.zeros(n, bool)
        stop[roots[~domain | fixed]] = True
        fixed |= stop[roots] & domain
    stats["coincident_fixed_count"] = int(fixed.sum()) - before
    domain &= ~fixed
    seeds = seeds[domain[seeds]]
    stats["accepted_seeds"] = len(seeds)
    if not len(seeds):
        raise ValueError("no seed inside the permitted, unfrozen region")
    if len(links):
        mark = np.zeros(n, bool)
        mark[roots[seeds]] = True
        seeds = np.flatnonzero(mark[roots] & domain)
    if len(seeds) > cap:
        raise ValueError("selection exceeds max_vertices")
    if not total:
        domain[:] = False
        domain[seeds] = True
    else:
        domain &= candidates
    all_edges = edges if boundary else None
    edges = edges[domain[edges[:, 0]] & domain[edges[:, 1]]]
    links = links[domain[links].all(axis=1)]
    graph = np.vstack((edges, links)) if len(links) else edges
    dist = _distances(point, graph, seeds, radius, falloff, cap)
    if boundary:
        inset = _inset(point, all_edges, links, dist, boundary)
        stats["boundary_count"] = int(inset.sum())
        if inset.any():
            fixed |= inset
            domain &= ~inset
            seeds = seeds[~inset[seeds]]
            if not len(seeds):
                raise ValueError("selection fully blocked by boundary_mm")
            graph = graph[~inset[graph].any(axis=1)]
            dist = _distances(point, graph, seeds, radius, falloff, cap)
    allowed = np.flatnonzero(np.isfinite(dist))
    core = dist[allowed] <= _outer_distance(radius, 0.)
    weights = np.ones(len(allowed))
    if falloff:
        t = np.clip((total - dist[allowed[~core]]) / falloff, 0., 1.)
        weights[~core] = t * t * (3. - 2. * t)
    if np.any(weights <= 0) or not len(allowed) or np.any(~domain[allowed]):
        raise ValueError("invalid selection domain or weights")
    inside = np.isfinite(dist)
    stats["surviving_seeds"] = int(inside[original_seeds].sum())
    induced = graph[inside[graph].all(axis=1)]
    labels = _components(n, induced)
    _, counts = np.unique(labels[allowed], return_counts=True)
    stats.update(core_count=int(core.sum()), falloff_count=int((~core).sum()),
                 allowed_count=len(allowed), fixed_count=int(fixed.sum()),
                 components=len(counts), largest_components=np.sort(counts)[-16:][::-1].tolist(),
                 local_edges=len(induced), virtual_links=int(inside[links].all(axis=1).sum()),
                 max_distance_mm=float(dist[allowed].max()))
    return dict(core=allowed[core].tolist(), falloff=allowed[~core].tolist(),
                fixed=np.flatnonzero(fixed).tolist(), weights=weights.tolist(),
                allowed=allowed.tolist(), stats=stats)
