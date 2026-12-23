"""Mirror edits, never the existing shape. Pair once on the immutable source cage."""
from collections import deque

import numpy as np

from .mesh import require


def enabled(c, spec):
    # Standalone numeric patches have no object origin. Blender cages always have one.
    value = spec.get("symmetry_x", "local_mm" in c.attrs)
    require(type(value) is bool, "symmetry_x must be a boolean")
    return value


def partners(c):
    """Seed reciprocal matches, then walk opposite oriented polygons across paired edges.

    On a nonmanifold seam, ambiguous correspondence, different valence or large offset,
    leave unresolved. Never choose the nearest of several possible sheets.
    """
    if hasattr(c, "_x_partner"):
        return c._x_partner
    xyz = c.attrs.get("local_mm", c.p)
    opposite = np.full(c.n, -1, dtype=np.int32)
    degree = np.bincount(c.e.ravel(), minlength=c.n)
    buckets = {}
    for i, (x, y, z) in enumerate(np.rint(xyz * 1000).astype(np.int64).tolist()):
        k = (x, y, z)
        buckets[k] = i if k not in buckets else -1
    for (x,y,z), i in buckets.items():
        j = buckets.get((-x,y,z), -1)
        if i >= 0 and j >= 0 and degree[i] == degree[j]:
            opposite[i] = j
    # A vertex lying on X=0 can still be one side of a narrow double row.
    # Seed a center only when the neighboring edges support that assumption.
    for i in np.flatnonzero(opposite == np.arange(c.n)):
        neighbors = c.adjacent(i)
        if any(abs(xyz[v,0]) > .0005 for v in neighbors) and not any(
                v != opposite[v] and opposite[v] in neighbors for v in neighbors):
            opposite[i] = -1
    if np.any(opposite < 0):
        rings = {}
        faces = []
        incident = [[] for _ in range(c.n)]
        for f, (start, count) in enumerate(zip(c.starts.tolist(), c.counts.tolist())):
            face = c.loops[start:start+count].tolist()
            faces.append(face)
            for k, a in enumerate(face):
                incident[a].append(f)
                edge = (a, face[(k+1) % count])
                rings[edge] = (f, k) if edge not in rings else None
        queue = deque(range(len(faces)))
        while queue:
            f = queue.popleft()
            face = faces[f]
            if all(opposite[i] >= 0 for i in face):
                continue
            n = len(face)
            proposals = set()
            for k, a in enumerate(face):
                b = face[(k+1) % n]
                hit = rings.get((opposite[b], opposite[a]))
                if not hit or not rings.get((a, b)):
                    continue
                other, offset = hit
                if len(faces[other]) == n:
                    proposals.add(tuple(faces[other][(offset+1+k-j) % n] for j in range(n)))
            if len(proposals) != 1:
                continue
            dest = proposals.pop()
            if any(opposite[a] not in (-1,b) or opposite[b] not in (-1,a)
                   or degree[a] != degree[b] for a,b in zip(face,dest)):
                continue
            for a,b in zip(face,dest):
                if opposite[a] >= 0 or opposite[b] >= 0:
                    continue
                # An oriented, self-corresponding face can identify a slightly
                # off-axis seam. Keep its original X, never snap it to zero.
                if a == b and abs(xyz[a,0]) > .1:
                    continue
                if a != b and xyz[a,0]*xyz[b,0] >= 0 and max(abs(xyz[a,0]), abs(xyz[b,0])) > .1:
                    continue
                if np.linalg.norm(xyz[a]*(-1,1,1)-xyz[b]) > 10.:
                    continue
                opposite[a], opposite[b] = b, a
                queue.extend(incident[a])
                queue.extend(incident[b])
    # Coincident locations alone cannot establish edge correspondence on layered meshes.
    linked = opposite[c.e]
    complete = (linked >= 0).all(axis=1)
    def keys(edges):
        a, b = np.sort(edges.astype(np.int64), axis=1).T
        return a*c.n+b
    conflicts = complete & ~np.isin(keys(linked), keys(c.e))
    if conflicts.any():
        invalid = np.concatenate((c.e[conflicts], linked[conflicts])).ravel()
        opposite[invalid] = -1
    opposite.flags.writeable = False
    c._x_partner = opposite
    return opposite


def reflected(c, delta):
    local = delta @ np.linalg.inv(c.matrix).T
    local[:, 0] *= -1
    return local @ c.matrix.T


def mirror(c, idx, delta, domain, mask, held=(), *, rigid=()):
    """Sparse paired write set. Reject competing targets or a blocked counterpart."""
    table = partners(c)
    moving = np.any(delta != 0, axis=1)
    src = idx[moving]
    dst = table[src]
    missing = src[dst < 0]
    if len(missing):
        raise ValueError(f"Unresolved local X mirror for {len(missing)} points: {missing[:8].tolist()}")
    blocked = ~domain[dst] | (mask[src] != mask[dst]) | np.isin(dst, held)
    if blocked.any():
        raise ValueError(f"X mirror outside allow, locked or differently masked: {dst[blocked][:8].tolist()}")
    rows = np.union1d(idx, dst)
    result = np.zeros((len(rows), 3), float)
    result[np.searchsorted(rows, idx)] = delta
    twin = reflected(c, delta[moving])
    out = np.searchsorted(rows, dst)
    center = src == dst
    both = np.any(result[out] != 0, axis=1) & ~center
    bad = both & (np.linalg.norm(result[out] - twin, axis=1) > 1e-6)
    if bad.any():
        raise ValueError(f"Conflicting X mirror targets at {dst[bad][:8].tolist()}. Send one side only.")
    result[out[~both & ~center]] = twin[~both & ~center]
    # Center points stay on their original plane, and bilateral roundoff is shared.
    shared = center | both
    result[out[shared]] = (result[out[shared]] + twin[shared]) * .5
    # A regular stroke can slide along the symmetry plane. A promised rigid
    # translation must retain the requested vector, not merely its length or
    # the distances *within* the group. Compare before caching the projection.
    if len(rigid):
        selected = np.isin(idx, rigid)
        applied = result[np.searchsorted(rows, idx[selected])]
        require(np.allclose(applied, delta[selected], atol=1e-9, rtol=0.),
                "X mirror would change a requested rigid translation")
    return rows, result


def validate(c, actual):
    """Reject changes lost to float32 on just one side, before signing or saving."""
    ids = np.flatnonzero(np.any(actual != 0, axis=1))
    dst = partners(c)[ids]
    require((dst >= 0).all() and np.all(np.any(actual[dst] != 0, axis=1)),
            "Missing X mirror after quantization")
    error = np.linalg.norm(actual[dst]-reflected(c, actual[ids]), axis=1)
    peak = float(error.max(initial=0.))
    require(peak <= .001, "X mirror residual exceeds one micron")
    return dict(paired=int((ids < dst).sum()), center=int((ids == dst).sum()), max_error_mm=peak)
