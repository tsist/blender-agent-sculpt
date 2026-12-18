"""Order-independent brush fields for a fixed control cage.

All controls see one input. Hard exclusions are barriers to graph traversal.
Followers have absolute translation, and interpolate into the surrounding
coordinated field. Only explicit additive recipes sum displacements.
"""
from dataclasses import dataclass
import numpy as np

from .mesh import Regions, bounds, fields, ids, name, number, radius, require, sequence, unit, vector


def falloff(distance, reach, curve):
    if reach == 0 or curve == "flat":
        return np.isfinite(distance).astype(float)
    t = np.clip(1. - distance / reach, 0., 1.)
    if curve == "smooth":
        return t*t*(3. - 2.*t)
    if curve == "linear":
        return t
    if curve == "sharp":
        return t*t
    if curve == "cosine":
        return .5 - .5*np.cos(np.pi*t)
    raise ValueError("Unknown falloff")


@dataclass
class Field:
    key: str
    idx: np.ndarray
    weight: np.ndarray
    displacement: np.ndarray
    anchor: np.ndarray
    priority: np.ndarray


def _grab(c, regions, permitted, item):
    fields(item, ("id", "kind"), ("seeds", "seed_region", "metric", "radius_mm", "rings",
                                    "falloff", "direction", "delta_mm", "distance_mm", "region",
                                    "strength", "axis"))
    domain = permitted if "region" not in item else (permitted & regions[item["region"]])
    require(("seeds" in item) != ("seed_region" in item), "Give either seeds or a seed_region")
    seed = ids(item["seeds"], c.n) if "seeds" in item else np.flatnonzero(regions[item["seed_region"]])
    metric, reach = radius(item)
    curve = item.get("falloff", "smooth")
    require(curve in ("flat", "smooth", "linear", "sharp", "cosine"), "Unknown falloff")
    # Ring N is the final included ring. Zero weight starts at N+1.
    distance = c.distance(seed, reach, domain, metric)
    raw = falloff(distance, reach + int(metric == "rings"), curve)
    idx = np.flatnonzero(raw > 0)
    mode = item.get("direction", "world")
    if mode in ("world", "local"):
        require("delta_mm" in item and "distance_mm" not in item and "axis" not in item,
                "world/local require delta_mm only")
        delta = vector(item["delta_mm"])
        if mode == "local":
            # Axis directions follow object orientation; magnitudes are physical millimetres.
            axes = unit(c.matrix.T)
            require(np.allclose(axes @ axes.T, np.eye(3), atol=1e-6),
                    "Sheared local axes, use a world vector")
            delta = delta @ axes
        require(np.linalg.norm(delta) > 0, "Zero grab")
        displacement = np.broadcast_to(delta, (len(idx), 3))
    else:
        require("delta_mm" not in item and "distance_mm" in item, "Expected signed distance_mm")
        require(("axis" in item) == (mode == "tangent"), "Only tangent requires axis")
        magnitude = number(item["distance_mm"])
        require(magnitude != 0, "Zero distance")
        if mode == "mean_normal":
            direction = np.broadcast_to(unit(c.normals[seed].sum(axis=0)), (len(idx), 3))
        elif mode in ("normal", "tangent"):
            direction = unit(c.normals[idx])
            if mode == "tangent":
                axis = unit(vector(item["axis"]))
                direction = unit(axis - (direction @ axis)[:, None] * direction)
        else:
            raise ValueError("Expected world, local, normal, mean_normal or tangent direction")
        displacement = direction * magnitude
    # Even for a flat falloff there is a distinction between an anchor and
    # the outer footprint. Keep this information for splitting opposed fields.
    exact = np.isin(idx, seed)
    priority = raw[idx] if curve != "flat" or reach == 0 else 1. / (1. + distance[idx]/reach)
    return Field(item["id"], idx, raw[idx], displacement*number(item.get("strength", 1), 1e-9, 1),
                 exact, priority)


def _slide(c, domain, item):
    fields(item, ("id", "kind", "edges", "factor"))
    pairs = sequence(item["edges"], 50000)
    for pair in pairs:
        sequence(pair, 2, 2)
        ids(pair, c.n)
    src, dest = np.array(pairs, int).T
    require(len(set(src)) == len(src), "Slide source appears twice")
    require(domain[src].all(), "Cannot slide a protected or out-of-scope point")
    require(all(b in c.adjacent(a) for a, b in pairs), "Not an existing cage edge")
    vec = c.p[dest] - c.p[src]
    require((np.linalg.norm(vec, axis=1) > 1e-10).all(), "Cannot slide along collapsed edge")
    return Field(item["id"], src, np.ones(len(src)), vec*number(item["factor"], 1e-9, .999999),
                 np.ones(len(src), bool), np.ones(len(src)))


def _relax(c, regions, domain, item):
    fields(item, ("id", "kind", "region", "factor"))
    idx = np.flatnonzero(regions[item["region"]] & domain)
    require(len(idx), "Empty relax region")
    # Jacobi step projected onto the original tangent plane, never flood across seams.
    a, b = c.e.ravel(), c.e[:, ::-1].ravel()
    hit = c.mark(idx)[a]
    local = np.searchsorted(idx, a[hit])
    total = np.zeros((len(idx), 3))
    count = np.bincount(local, minlength=len(idx))
    require(count.min() >= 2, "Cannot relax a loose or dangling vertex")
    np.add.at(total, local, c.p[b[hit]])
    v = total / count[:, None] - c.p[idx]
    normals = unit(c.normals[idx])
    tangent = v - np.sum(v*normals, axis=1)[:, None]*normals
    tangent *= number(item["factor"], 1e-9, 1)
    # A stationary point is no relaxation instruction. In particular it must
    # not halve a coincident Grab by contributing a zero vector of weight one.
    moving = np.linalg.norm(tangent, axis=1) > 1e-10
    idx, tangent = idx[moving], tangent[moving]
    return Field(item["id"], idx, np.ones(len(idx)), tangent,
                 np.ones(len(idx), bool), np.ones(len(idx)))


def _follow(c, regions, domain, mask, item):
    fields(item, ("id", "kind", "region", "delta_mm", "fade_mm"))
    rigid = regions[item["region"]]
    require(domain[rigid].all() and not mask[rigid].any(),
            "Rigid follow intersects a fixed, masked or forbidden point")
    v = vector(item["delta_mm"])
    require(np.linalg.norm(v) > 0, "Zero follow")
    reach = number(item["fade_mm"], 0)
    d = c.distance(np.flatnonzero(rigid), reach, domain)
    weight = falloff(d, reach, "smooth")
    idx = np.flatnonzero(weight > 0)
    return Field(item["id"], idx, weight[idx], np.broadcast_to(v, (len(idx), 3)),
                 rigid[idx], weight[idx])


def _mix(c, brushes, mode):
    # Work in a sparse footprint; never allocate a controls x all-vertices matrix.
    out = np.zeros_like(c.p)
    overlap = c.empty()
    if not brushes:
        return out, overlap
    total = np.zeros(c.n)
    peak = np.zeros(c.n)
    for f in brushes:
        i, w = f.idx, f.weight
        overlap[i] |= total[i] > 0
        total[i] += w
        peak[i] = np.maximum(peak[i], w)
        out[i] += w[:, None] * f.displacement
    if mode == "add":
        return out, overlap
    # Normalize by the total and restore the strongest envelope. Two identical
    # weak grabs must not amplify their tails, even if their sum is below one.
    active = total > 0
    out[active] *= (peak[active] / total[active])[:, None]
    return out, overlap


def _resolve(c, brushes, followers, overlap, rigid, out, mode, conflict):
    """Resolve opposition only after gathering every kind of influence."""
    split = c.empty()
    if not overlap.any():
        return split, {}
    # Detect conflicts pairwise, so a third control cannot hide an opposing pair.
    by_point = {}
    for f in brushes + followers:
        for k in np.flatnonzero(overlap[f.idx]):
            i = int(f.idx[k])
            by_point.setdefault(i, []).append((f.weight[k], f.displacement[k], f.key,
                                               f.anchor[k], f.priority[k]))
    impact = {}
    follow_ids = {f.key for f in followers}
    for i, contributions in by_point.items():
        sources = [[t[2]] for t in contributions]
        if mode == "add":
            # Preserve the *sum* on the ordinary side, including a signed
            # cancellation. Normalizing individual brush fields here would
            # silently turn add into coordinate mode at any opposing halo.
            ordinary = [t for t in contributions if t[2] not in follow_ids]
            if ordinary:
                contributions = [t for t in contributions if t[2] in follow_ids]
                if not contributions:
                    continue
                envelope = max(t[0] for t in ordinary)
                result = sum(t[0]*t[1] for t in ordinary)
                sources = [[t[2]] for t in contributions] + [[t[2] for t in ordinary]]
                contributions.append((envelope, result/envelope, None, any(t[3] for t in ordinary),
                                      max(t[4] for t in ordinary)))
        w = np.array([t[0] for t in contributions])
        v = np.array([t[1] for t in contributions])
        length = np.linalg.norm(v, axis=1)
        opposed = (v @ v.T) < -0.1*np.outer(length, length)
        if not opposed.any():
            continue
        keys = [key for j in np.flatnonzero(opposed.any(axis=1)) for key in sources[j]]
        where = str(i) + " (" + ", ".join(keys) + ")"
        require(conflict == "split", "Opposite controls overlap at vertex " + where)
        # Two incompatible exact targets cannot be reconciled by relative reach.
        exact = np.array([t[3] for t in contributions])
        require(not opposed[np.ix_(exact, exact)].any(), "Contradictory core targets at " + where)
        split[i] = True
        for key in keys:
            impact[key] = impact.get(key, 0) + 1
        if rigid[i]:
            continue
        # Partition overlapping supports by relative influence, then recompute.
        # A tie forms a smooth boundary, not two full sequential displacements.
        priority = np.array([t[4] for t in contributions])
        local = (priority / priority.max()) ** 4
        if exact.any():
            local[~exact] = 0.
        out[i] = w.max() * (local @ v) / local.sum()
    return split, impact


def protection(c, regions, spec):
    """Build fresh ephemeral protections. Native layers always remain in effect."""
    permitted = regions[spec["allow"]]
    require(permitted.sum() <= 100000, "Please narrow the work area to 100000 cage points")
    fixed = c.hidden.copy()
    for label in sequence(spec.get("fixed", []), 128, 0):
        fixed |= regions[label]
    mask = c.mask.copy()
    for layer in sequence(spec.get("masks", []), 64, 0):
        if isinstance(layer, dict) and "samples" in layer:
            fields(layer, ("samples",))
            pairs = sequence(layer["samples"], min(100000, c.n))
            for pair in pairs:
                sequence(pair, 2, 2)
            ids([pair[0] for pair in pairs], c.n)
            for i, value in pairs:
                mask[i] = max(mask[i], number(value, 0., 1.))
            continue
        fields(layer, ("region", "value"), ("fade_mm",))
        value = number(layer["value"], 0., 1.)
        span = number(layer.get("fade_mm", 0), 0)
        marked = regions[layer["region"]]
        if span:
            d = c.distance(np.flatnonzero(marked), span, permitted | marked)
            mask = np.maximum(mask, value * falloff(d, span, "smooth"))
        else:
            mask[marked] = np.maximum(mask[marked], value)
    fixed |= mask >= 1.
    return permitted, fixed, mask


def solve(c, spec, *, omit=()):
    """Return proposed world-space displacements, the allowed domain and a provenance report."""
    fields(spec, ("target", "regions", "allow", "controls", "max_mm"),
           ("fixed", "masks", "mix", "conflict", "max_stretch", "trace"))
    name(spec["target"])
    number(spec["max_mm"], 1e-9)
    number(spec.get("max_stretch", 1.5), 1., 10.)
    mix = spec.get("mix", "coordinate")
    conflict = spec.get("conflict", "split")
    require(mix in ("coordinate", "add") and conflict in ("split", "reject"), "Bad composition mode")
    require(mix != "add" or "conflict" not in spec, "Explicit addition does not use conflict policy")
    regions = Regions(c, spec["regions"])
    permitted, fixed, mask = protection(c, regions, spec)
    domain = permitted & ~fixed
    require(domain.any(), "Empty effective domain")
    controls = sequence(spec["controls"], 64)
    names = [name(item["id"]) for item in controls]
    require(len(set(names)) == len(names), "Duplicate control id")
    require(set(omit) <= set(names), "Unknown control to omit")
    brushes, followers, summary = [], [], []
    hits = c.empty()
    cost = 0
    for item in sorted(controls, key=lambda x: x["id"]):
        if item["id"] in omit:
            continue
        kind = item["kind"]
        if kind == "grab":
            f = _grab(c, regions, domain, item)
        elif kind == "slide":
            f = _slide(c, domain, item)
        elif kind == "relax":
            f = _relax(c, regions, domain, item)
        elif kind == "follow":
            f = _follow(c, regions, domain, mask, item)
        else:
            raise ValueError("Unknown control kind")
        cost += len(f.idx)
        require(cost <= 1000000, "Batch influence budget exceeded")
        require(len(f.idx) > 0 and np.any(f.displacement), "Empty or ineffective control " + f.key)
        (followers if kind == "follow" else brushes).append(f)
        hits[f.idx] = True
        summary.append(dict(id=f.key, kind=kind, covered=len(f.idx),
                            peak_mm=float(np.linalg.norm(f.displacement*f.weight[:, None], axis=1).max())))
    displacement, overlap = _mix(c, brushes, mix)
    rigid = c.empty()
    if followers:
        # Hard cores own their points. Multiple soft halos mix by weighted mean.
        halo, weight, strongest = np.zeros_like(c.p), np.zeros(c.n), np.zeros(c.n)
        hard = np.zeros_like(c.p)
        for f in followers:
            idx, w = f.idx, f.weight
            overlap[idx] |= weight[idx] > 0
            exact = idx[f.anchor]
            require(not rigid[exact].any(), "Overlapping rigid follow cores")
            rigid[exact] = True
            hard[exact] = f.displacement[f.anchor]
            weight[idx] += w
            halo[idx] += f.displacement * w[:, None]
            strongest[idx] = np.maximum(strongest[idx], w)
        active = weight > 0
        alpha = strongest[active, None]
        displacement[active] = (1.-alpha)*displacement[active] + alpha*halo[active]/weight[active, None]
        displacement[rigid] = hard[rigid]
        for f in brushes:
            overlap[f.idx] |= active[f.idx]
    split, impact = _resolve(c, brushes, followers, overlap, rigid, displacement, mix, conflict)
    displacement *= (1. - mask[:, None])
    require(np.isfinite(displacement).all() and not displacement[~domain].any(),
            "Nonfinite displacement or protection breach")
    diagnostics = {}
    for record in summary:
        diagnostics[record["id"]] = record
        record["opposed"] = impact.get(record["id"], 0)
    for f in brushes:
        blocked = int(rigid[f.idx].sum())
        diagnostics[f.key]["overridden_by_rigid"] = blocked
        require(blocked != len(f.idx), "Entire control overridden by rigid target: " + f.key)
    trace = {}
    if "trace" in spec:
        sequence(spec["trace"], 512)
        for item in ids(spec["trace"], c.n):
            i = int(item)
            trace[str(i)] = dict(allowed=bool(domain[i]), fixed=bool(fixed[i]), mask=float(mask[i]),
                                 covered=bool(hits[i]), split=bool(split[i]), rigid=bool(rigid[i]),
                                 predicted_mm=displacement[i].tolist(), inputs=[])
        for f in brushes + followers:
            for k in np.flatnonzero(np.isin(f.idx, spec["trace"])):
                trace[str(f.idx[k])]["inputs"].append(dict(
                    id=f.key, weight=float(f.weight[k]), anchor=bool(f.anchor[k]),
                    vector_mm=f.displacement[k].tolist()))
    # Quantization is applied by the Blender adapter; report predicted and actual separately.
    report = dict(regions=regions.summary(False), controls=summary, mix=mix,
                  allowed=np.flatnonzero(domain).tolist(), fixed_inside=np.flatnonzero(fixed & permitted).tolist(),
                  covered=np.flatnonzero(hits).tolist(), requested_count=int(permitted.sum()),
                  overlap=np.flatnonzero(overlap).tolist(), split=np.flatnonzero(split).tolist(),
                  follow_core=np.flatnonzero(rigid).tolist(), masked=int(((mask > 0) & domain).sum()),
                  bounds_mm=bounds(c.p[hits]), omitted=list(omit), trace=trace)
    return displacement, domain, report
