"""Offline proposal for independent thin sheets. Input and output in world mm."""
from collections.abc import Mapping
import numpy as np


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _ids(values, n):
    values = list(values)
    _check(0 < len(values) <= 100000 and
           all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) and 0 <= i < n
               for i in values) and len(values) == len(set(values)), "Invalid/duplicate indices")
    return sorted(map(int, values))


def _number(value):
    _check(isinstance(value, (int, float, np.integer, np.floating)) and
           not isinstance(value, bool) and np.isfinite(float(value)), "Invalid scalar")
    return float(value)


def _samples(values, ids, n):
    _check(isinstance(values, Mapping) and _ids(values, n) == ids,
           "Depths must be keyed by every selected vertex and no others")
    return np.array([_number(values[i]) for i in ids])


def _project(points, polygons, k):
    """First triangulation diagonal, only a unique signed depth is accepted."""
    axes = [a for a in range(3) if a != k]
    uv = points[:, axes]
    hits = [[] for _ in points]
    for polygon in polygons:
        xy = polygon[:, axes]
        possible = np.flatnonzero(((uv >= xy.min(0)-1e-8) & (uv <= xy.max(0)+1e-8)).all(1))
        if not len(possible):
            continue
        side = np.roll(xy, -1, 0)-xy
        nxt = np.roll(side, -1, 0)
        turns = side[:, 0]*nxt[:, 1] - side[:, 1]*nxt[:, 0]
        _check(np.all(turns > 1e-10) or np.all(turns < -1e-10),
               "Candidate support face is edge-on, degenerate or nonconvex")
        for j in range(2, len(xy)):
            matrix = np.stack([xy[j-1]-xy[0], xy[j]-xy[0]])
            ab = (uv[possible]-xy[0]) @ np.linalg.inv(matrix)
            coeff = np.column_stack((1-ab.sum(1), ab))
            depths = coeff @ polygon[[0, j-1, j], k]
            for row, depth, inside in zip(possible, depths, coeff.min(1) >= -1e-9):
                if inside:
                    hits[row].append(depth)
    out = []
    for i, values in enumerate(hits):
        _check(values, f"No hit for sorted row {i}")
        _check(np.ptp(values) < 1e-7, f"Ambiguous support for sorted row {i}")
        out.append(np.mean(values))
    return np.array(out)


def _range(v):
    return [float(np.min(v)), float(np.median(v)), float(np.max(v))]


def _solve(x, edges, gap, target, k, sign, slope):
    # Regularized Gaussian interpolation in the fixed view plane. A single
    # scale factor bounds every edge's displacement difference, including tips.
    a, b = edges.T
    vector = x[b]-x[a]
    length = np.linalg.norm(vector, axis=1)
    _check(length.min() > 1e-8, "Zero-length sheet edge")
    uv = np.delete(x, k, axis=1)
    r2 = np.sum((uv[:, None]-uv)**2, axis=2)
    width = max(np.sqrt(r2.max())*.10, 1.5*np.median(np.sqrt(r2[a, b])))
    _check(width > 1e-8, "Edge-on sheet")
    kernel = np.exp(-.5*r2/width**2)
    offset = target-gap
    residual = offset-np.median(offset)
    correction = kernel @ np.linalg.solve(kernel + .45*np.eye(len(x)), residual)
    raw_slope = np.max(abs(correction[b]-correction[a])/length)
    if raw_slope > slope:
        correction *= slope/raw_slope
    move = correction + np.median(offset-correction)
    predicted = gap+move
    _check(np.all(np.isfinite(predicted)) and predicted.min() > 0,
           "Smoothed fit predicts penetration; refine support or target")
    vector[:, k] += sign*(move[b]-move[a])
    ratio = np.linalg.norm(vector, axis=1)/length
    return sign*move, dict(count=len(x), width_mm=float(width),
        gap_mm=_range(gap), predicted_mm=_range(predicted), ratio=_range(ratio),
        shortest_mm=[float(length.min()), float((length*ratio).min())],
        max_slope=float(np.max(abs(move[b]-move[a])/length)))


def fit_sheet(paths, sheet_ids, support_face_ids, *, axis, gap_mm, support_mm=None,
              sheet_mm=None, name="seat", max_slope=.16):
    """Return (studio exact step, diagnostics). No changes to the supplied Paths.

    axis is outward along one cardinal axis, e.g. [0,-1,0]. gap_mm is
    positive and specifies the median predicted gap per component. Pass complete
    independent sheet components, current support face IDs and the matching
    current Paths query. With no samples, project to control faces directly.

    Optional support_mm maps each sheet ID to dot(hit, unit_axis). If those
    unique hits were measured at evaluated sheet points, also pass sheet_mm
    mapping each ID to dot(evaluated_point, unit_axis). External samples replace
    control projection. Their provenance, matching rays and unique hits MUST be
    checked by the caller. Predicted gaps at evaluated points assume a one-to-one
    transfer of displacement. Recheck after subdivision. Arrays in diagnostics
    are [min,median,max] except shortest_mm=[before,after]. Only for small sheets.
    Run as the sole step under the original studio protections on this version.
    """
    _check(isinstance(name, str) and 0 < len(name) <= 200 and name.strip() == name
           and chr(0) not in name, "Invalid step name")
    _check(np.shape(axis) == (3,), "Expected XYZ axis")
    d = np.array([_number(v) for v in axis])
    _check(np.count_nonzero(d) == 1, "Select one signed world axis")
    k = int(np.argmax(abs(d)))
    sign = np.sign(d[k])
    target, slope = _number(gap_mm), _number(max_slope)
    _check(0 < target <= 1e6 and 0 <= slope < 1, "Invalid gap or slope")
    p = paths.p
    faces = paths.query["detail"]["faces"]
    ids, support = _ids(sheet_ids, len(p)), _ids(support_face_ids, len(faces))
    index = {i:r for r, i in enumerate(ids)}
    _check(np.isfinite(p[ids]).all(), "Nonfinite sheet coordinates")
    polygons = []
    for fid in support:
        face = faces[fid][3]
        _check(len(face) in (3,4) and len(set(face)) == len(face) and
               index.keys().isdisjoint(face) and np.isfinite(p[face]).all(),
               "Expected separate valid triangle or quad support")
        polygons.append(p[face])
    if support_mm is None:
        _check(sheet_mm is None and len(ids)*len(support) <= 6000000,
               "Missing support samples or too many candidate pairs")
        gap = sign*(p[ids,k]-_project(p[ids], polygons, k))
        source = "control"
    else:
        sheet = sign*p[ids,k] if sheet_mm is None else _samples(sheet_mm, ids, len(p))
        gap = sheet-_samples(support_mm, ids, len(p))
        source = "external"
    _check(np.isfinite(gap).all() and np.all(gap > 0), "Wrong axis or sheet intersects support")
    remaining = set(ids)
    delta = np.zeros_like(gap)
    parts = []
    while remaining:
        todo = [min(remaining)]
        remaining.remove(todo[0])
        for i in todo:
            neighbors = paths.adj[i]
            _check(neighbors and not neighbors.difference(index), "Select complete independent sheets")
            for j in sorted(neighbors & remaining):
                remaining.remove(j)
                todo.append(j)
        part = sorted(todo)
        _check(3 <= len(part) <= 512, "Expected 3-512 points per sheet")
        local = {i:r for r,i in enumerate(part)}
        edges = np.array([(local[i],local[j]) for i in part for j in sorted(paths.adj[i]) if i<j])
        rows = [index[i] for i in part]
        delta[rows], stats = _solve(p[part], edges, gap[rows], target, k, sign, slope)
        parts.append(stats)
    _check(np.isfinite(delta).all() and np.max(abs(delta)) <= 1e9, "Invalid displacement")
    vec = np.zeros((len(ids),3))
    vec[:,k] = delta
    step = dict(id=name, kind="exact", deltas=[[i,v] for i,v in zip(ids,vec.tolist())])
    return step, dict(source=source, gap_mm=_range(gap), predicted_mm=_range(gap+sign*delta),
                      delta_mm=_range(delta), parts=parts)
