"""Sparse, ordered edits on a single immutable neutral cage in world millimetres.

An Engine owns one frozen selection/protection plan for one version of the cage.
Create a new one on any source, object, version or config change. No Blender writes.
"""
from copy import deepcopy
from dataclasses import dataclass
import json

import numpy as np

from agent_sculpt_batch import symmetry
from agent_sculpt_batch.mesh import (
    Cage, Regions, fields, ids, integer, name, number, require, sequence, unit, vector,
)
from agent_sculpt_batch.solver import falloff, protection, solve as brush_solve


# Displacement budget, brush extent (both in local edge lengths), smoothing factor.
PRESETS = {"detail": (.6, 2, .25), "eye": (1., 3, .35),
           "face": (2., 5, .45), "body": (3., 6, .5)}


def _ordered(values, size):
    ids(values, size)  # validate; ids() sorts, paths must not
    return np.asarray(values, dtype=np.int32)


def _pairs(items, size):
    for pair in sequence(items, min(100000, size)):
        sequence(pair, 2, 2)
    return _ordered([i for i, _ in items], size), np.array([vector(x) for _, x in items])


def _arc(points):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    require(np.all(lengths > 1e-10), "Collapsed edge on path")
    return np.r_[0., np.cumsum(lengths)]


def _interp(at, knots, values):
    return np.column_stack([np.interp(at, knots, v) for v in values.T])


def _profile(rows, at, size, smooth):
    """Interpolate a tiny vector profile with clamped ends and no overshoot."""
    knots, values = [], []
    for row in sequence(rows, 64):
        height, value = sequence(row, 2, 2)
        height = number(height)
        if knots and height <= knots[-1]:
            raise ValueError(f"Knots must increase at {height:g} mm")
        knots.append(height)
        values.append(vector(value) if size == 3 else
                      [number(x, 1e-9) for x in sequence(value, 2, 2)])
    u = np.interp(at, knots, np.arange(len(knots)))
    i = u.astype(int)
    t = u-i
    if smooth:
        t = t*t*(3.-2.*t)
    v = np.asarray(values)
    return v[i]+(v[np.minimum(i+1, len(v)-1)]-v[i])*t[:, None]


def _nearest(ref, candidates, dst):
    """Pair the two layers on the immutable cage, never on a deformed support."""
    require(len(candidates)*len(dst) <= 12_000_000, "Narrow nearest transfer regions")
    stride = max(1, 131072//len(candidates))
    base = ref[candidates]
    src = np.empty_like(dst)
    for start in range(0, len(dst), stride):
        rows = dst[start:start+stride]
        distance = np.linalg.norm(ref[rows, None]-base, axis=2)
        best = distance.argmin(1)
        close = distance <= distance[np.arange(len(rows)), best, None]+1e-8
        ties = np.flatnonzero(close.sum(1) > 1)
        if len(ties):
            i = ties[0]
            raise ValueError(f"Ambiguous source at target {rows[i]}: {candidates[close[i]][:4]}, give pairs")
        src[start:start+stride] = candidates[best]
    return src


def _ranges(starts, lengths):
    """Flatten disjoint or overlapping integer slices without allocating a mesh mask."""
    offsets = np.cumsum(lengths)-lengths
    return np.arange(lengths.sum()) + np.repeat(starts-offsets, lengths)


def _incident(domain, vertices, face_starts=None):
    """Reverse index only the editable vertices, once per selection plan."""
    entries = np.flatnonzero(domain[vertices])
    selected = vertices[entries]
    index = np.r_[0, np.cumsum(np.bincount(selected, minlength=len(domain)))]
    ordered = entries[np.argsort(selected, kind="stable")]
    owners = ordered//2 if face_starts is None else np.searchsorted(face_starts, ordered, side="right")-1

    def lookup(rows):
        return np.unique(owners[_ranges(index[rows], index[rows+1]-index[rows])])
    return lookup


def _project(points, tri, axis):
    """Signed nearest line hit. Reject misses, ambiguous depths and grazing-only hits."""
    require(len(points)*len(tri) <= 12_000_000, "Narrow projection region or support")
    a, b, d = tri.transpose(1, 0, 2)
    e, f = b-a, d-a
    h = np.cross(axis, f)
    det = np.sum(e*h, axis=1)
    valid = np.abs(det) > 1e-10*np.linalg.norm(e, axis=1)*np.linalg.norm(f, axis=1)
    require(valid.any(), "No support facing projection axis")
    a, e, f, h, det = (x[valid] for x in (a, e, f, h, det))
    hit = []
    for i, p in enumerate(points):
        s = p - a
        u = np.sum(s*h, axis=1)/det
        q = np.cross(s, e)
        v = (q @ axis)/det
        inside = (u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9)
        t = (np.sum(f*q, axis=1)/det)[inside]
        require(len(t), f"No support at projection row {i}")
        nearest = t[np.argmin(abs(t))]
        tied = t[abs(t) <= abs(nearest)+1e-8]
        require(np.ptp(tied) < 1e-7, f"Ambiguous support at projection row {i}")
        hit.append(nearest)
    return np.array(hit)


@dataclass
class _Cached:
    key: str
    read: np.ndarray
    before: np.ndarray
    write: np.ndarray
    after: np.ndarray
    meta: dict
    adjustment: dict | None = None
    groups: frozenset = frozenset()


class SolveError(ValueError):
    """A rejected batch has reusable computations, never a committable result."""
    def __init__(self, message, steps, partial):
        super().__init__(message)
        self.retained = list(partial)
        self.blocked = [label for label in steps if label not in partial]
        self.adjustments = [dict(item.adjustment) for item in partial.values() if item.adjustment]


class _Stretch(ValueError):
    """Only this constraint can trigger an opted-in strength change."""


def _policy(steps, adapt):
    if adapt is None:
        return {}
    fields(adapt, ["ids"], ["minimum"])
    minimum = number(adapt.get("minimum", .65), 0., 1.)
    require(0 < minimum < 1, "Minimum is a fraction in (0,1)")
    result = {}
    for label in sequence(adapt["ids"], 256):
        require(name(label) in steps, f"Unknown adjustable step {label}")
        require(label not in result, f"Duplicate adjustable step {label}")
        require(steps[label].get("kind") in ("field", "align", "width", "arc_relax", "smooth"),
                f"Only field and line steps support adaptation: {label}")
        result[label] = minimum
    return result


class Engine:
    def __init__(self, cage, config):
        fields(config, ["regions", "allow"], ["fixed", "masks", "part", "max_mm", "max_stretch", "symmetry_x"])
        self.mirror_x = symmetry.enabled(cage, config)
        self.c = cage
        self.regions = Regions(cage, config["regions"])
        self.allow, self.fixed, self.mask = protection(cage, self.regions, config)
        self.domain = self.allow & ~self.fixed
        require(self.domain.any(), "No editable points")
        self.part = name(config.get("part", "detail"))
        require(self.part in PRESETS, "Unknown part")
        scale, self.reach, self.strength = PRESETS[self.part]
        self.edge = self._scale(self.domain)
        self.limit = number(config.get("max_mm", self.edge*scale), 1e-9)
        self.stretch = number(config.get("max_stretch", 1.5), 1., 10.)
        self.edges = _incident(self.domain, cage.e.ravel())
        self.faces = _incident(self.domain, cage.loops, cage.starts)
        self.cache = {}
        self.partial = {}

    def _scale(self, selected):
        if np.count_nonzero(selected) == 1:
            i = np.flatnonzero(selected)[0]
            start, _, lengths = self.c.graph
            sample = lengths[start[i]:start[i+1]]
            sample = sample[sample > 1e-10]
            require(len(sample), "No local noncollapsed edge for scale")
            return float(np.median(sample))
        edge = self.c.lengths
        touches = selected[self.c.e]
        good = (edge > 1e-10) & touches.all(1)
        if not good.any():
            good = (edge > 1e-10) & touches.any(1)
        require(good.any(), "No local noncollapsed edge for scale")
        return float(np.median(edge[good]))

    def _path(self, value):
        path = _ordered(value, self.c.n)
        require(len(path) >= 2, "At least two vertices per path")
        for a, b in zip(path[:-1], path[1:]):
            require(b in self.c.adjacent(a), f"Missing edge {a} to {b}")
        return path

    def _line(self, p, step, op):
        extra = {"align": ["targets"], "arc_relax": [], "smooth": [],
                 "width": ["peer", "width_mm"]}[op]
        fields(step, ["path", *extra], ["anchors", "strength", "iterations"])
        path = self._path(step["path"])
        hold = np.zeros(len(path), bool)
        if step.get("anchors", []) != []:
            anchor = ids(step["anchors"], self.c.n)
            hold = np.isin(path, anchor)
            require(hold.sum() == len(anchor), "Anchor outside path")
        soften = op in ("arc_relax", "smooth")
        if soften:
            hold[[0, -1]] = True
        if op == "align":
            target, values = _pairs(step["targets"], self.c.n)
            lookup = {v: i for i, v in enumerate(path)}
            require(all(v in lookup and not hold[lookup[v]] for v in target),
                    "Target outside path or on a locked anchor")
            rows = np.array([lookup[v] for v in target])
            # Unspecified ends act as zero-displacement knots in the interpolation.
            hold[[0, -1]] |= ~np.isin(path[[0, -1]], target)
        move = path[~hold]
        require(len(move) and self.domain[move].all(),
                "Empty path or protected vertex (specify anchors for fixed points)")
        weight = (1.-self.mask[path]) * number(step.get("strength", self.strength if soften else 1.), 1e-9, 1)
        weight[hold] = 0.
        rounds = integer(step.get("iterations", 1), 1, 64)
        x, read = p[path], path
        knots = np.flatnonzero(hold)
        if op == "align":
            knots = np.union1d(knots, rows)
        elif op == "width":
            peer = self._path(step["peer"])
            require(len(peer) == len(path) and not np.intersect1d(peer, move).size,
                    "Expected paired edges with stationary peer")
            width = step["width_mm"]
            if isinstance(width, list):
                width = np.array([number(w, 0) for w in sequence(width, len(path), len(path))])[:, None]
                require((width[~hold] > 0).all(), "Zero target width for moving point")
                width = width[~hold]
            else:
                width = number(width, 1e-9)
            read = np.union1d(path, peer)
        for _ in range(rounds):
            arc = _arc(x)
            delta = np.zeros_like(x)
            if op == "align":
                delta[rows] = values-x[rows]
                delta = _interp(arc, arc[knots], delta[knots])
            elif op == "width":
                gap = x[~hold]-p[peer[~hold]]
                delta[~hold] = unit(gap)*width-gap
            elif op == "arc_relax":
                # Redistribute only along the current piecewise linear arc, per anchor span.
                t = np.interp(np.arange(len(path)), knots, arc[knots])
                delta = _interp(t, arc, x)-x
            else:
                # Curvature flow with nonuniform spacing; straight runs stay straight.
                t = np.diff(arc)[:-1]/(arc[2:]-arc[:-2])
                delta[1:-1] = x[:-2]+t[:, None]*(x[2:]-x[:-2])-x[1:-1]
            x += delta*weight[:, None]
        return read, move, x[~hold], dict(strength=float(weight[~hold].max()), iterations=rounds)

    def _sheet(self, p, step):
        fields(step, ["region", "faces", "axis", "gap_mm"], ["strength"])
        c = self.c
        idx = np.flatnonzero(self.regions[step["region"]])
        require(self.domain[idx].all(), "Protected point on sheet")
        axis, gap = unit(vector(step["axis"])), number(step["gap_mm"])
        faces = ids(step["faces"], len(c.starts))
        require(np.isin(c.counts[faces], [3, 4]).all(), "Use triangles or convex quads for support")
        a = c.starts[faces]
        tri = c.loops[a[:, None]+[0, 1, 2]]
        q = a[c.counts[faces] == 4]
        if len(q):
            quads = c.loops[q[:, None]+[0, 1, 2, 3]]
            side = np.roll(p[quads], -1, axis=1)-p[quads]
            turns = np.cross(side, np.roll(side, -1, axis=1)) @ axis
            require(((turns > 0).all(1) | (turns < 0).all(1)).all(),
                    "Nonconvex or edge-on support quad in projection")
            tri = np.vstack([tri, quads[:, [0, 2, 3]]])
        require(not np.intersect1d(idx, tri).size, "Sheet overlaps its own support")
        depth = _project(p[idx], p[tri], axis)
        weight = (1.-self.mask[idx])*number(step.get("strength", 1.), 1e-9, 1.)
        x = p[idx]+((depth+gap)*weight)[:, None]*axis
        return np.union1d(idx, tri), idx, x, dict(gap_mm=gap, max_hit_mm=float(abs(depth).max()))

    def _brush(self, p, step):
        fields(step, ["controls"], ["mix", "conflict"])
        c, refs = self.c, set()
        read = c.empty()
        front = normals = False
        for item in sequence(step["controls"], 64):
            require(isinstance(item, dict), "Expected brush control")
            kind = name(item["kind"])
            for key in ("region", "seed_region"):
                if key in item:
                    refs.add(name(item[key]))
            if kind == "grab":
                if not ("radius_mm" in item or "rings" in item or item.get("metric") == "rings"):
                    seed = c.mark(ids(item["seeds"], c.n)) if "seeds" in item else self.regions[item["seed_region"]]
                    item["radius_mm"] = self.reach*self._scale(seed)
                if item.get("metric") == "sphere":
                    read |= self.domain if "region" not in item else self.regions[item["region"]]
                elif item.get("radius_mm", 0):
                    front = True
                if item.get("direction") in ("normal", "mean_normal", "tangent"):
                    normals = True
            elif kind == "follow":
                if "fade_mm" not in item:
                    item["fade_mm"] = self.reach*self._scale(self.regions[item["region"]])
                front |= bool(item["fade_mm"])
            elif kind == "relax":
                item.setdefault("factor", self.strength)
                read |= self.regions[item["region"]] & self.domain
                front = normals = True
            elif kind == "slide":
                for pair in sequence(item["edges"], 50000):
                    read[ids(pair, c.n)] = True
        # Freeze named selections, native protections and fade weights at batch start.
        # Brush distances and normals however must see the preceding step's geometry.
        live = Cage(p, c.e, c.loops, c.starts, matrix=c.matrix, native_mask=self.mask,
                    hidden=self.fixed)
        regions = {k: {"ids": np.flatnonzero(self.regions[k]).tolist()} for k in refs}
        key = "editable"
        while key in regions:
            key += "_"
        regions[key] = {"ids": np.flatnonzero(self.domain).tolist()}
        delta, _, plan = brush_solve(live, dict(target="studio", regions=regions, allow=key,
                                               max_mm=self.limit, symmetry_x=False, **step))
        idx = np.asarray(plan["covered"], int)
        read[idx] = True
        # Constant point grabs and ring weights don't depend on adjacent positions.
        rows = np.flatnonzero(read & self.domain)
        if front:
            read[c.e[self.edges(rows)].ravel()] = True
        if normals:
            faces = self.faces(rows)
            read[c.loops[_ranges(c.starts[faces], c.counts[faces])]] = True
        meta = {k: plan[k] for k in ("follow_core", "split", "overlap", "controls")}
        return np.flatnonzero(read), idx, p[idx]+delta[idx], meta

    def _smooth_offsets(self, idx, delta, rounds):
        # Jacobi on field vectors only. Stay inside a single editable footprint,
        # with no coupling across disconnected sheets or through fixed vertices.
        edges = self.c.e[self.edges(idx)]
        inner = edges[self.c.mark(idx)[edges].all(1)]
        i, j = np.searchsorted(idx, inner).T
        valence = np.bincount(np.r_[i, j], minlength=len(idx))
        a = self.strength
        for _ in range(rounds):
            flow = np.zeros_like(delta)
            diff = delta[j]-delta[i]
            np.add.at(flow, i, diff)
            np.add.at(flow, j, -diff)
            delta += (a/np.maximum(valence, 1))[:, None]*flow
        return delta

    def _field(self, p, step):
        fields(step, ["region"], ["origin_mm", "axis", "lateral", "knots", "scale",
                                  "curve", "strength", "center_mm", "radius_mm",
                                  "positive", "negative", "blend_mm", "cap_mm",
                                  "bounds_mm", "fade_mm", "rigid", "smooth_iterations"])
        require("cap_mm" not in step or "scale" in step, "cap_mm requires scale")
        require("fade_mm" not in step or "bounds_mm" in step, "fade_mm requires bounds_mm")
        require("blend_mm" not in step or "positive" in step or "negative" in step,
                "blend_mm requires positive or negative")
        selected = self.regions[step["region"]] & self.domain
        idx = np.flatnonzero(selected)
        require(len(idx), "Empty editable field region")
        axis = unit(vector(step.get("axis", [0, 0, 1])))
        lateral = vector(step.get("lateral", [1, 0, 0] if abs(axis[0]) < .999 else [0, 1, 0]))
        lateral = unit(lateral-(lateral @ axis)*axis)
        basis = np.stack([lateral, np.cross(axis, lateral), axis])
        origin = vector(step.get("origin_mm", [0, 0, 0]))
        pos = (p[idx]-origin) @ basis.T
        curve = name(step.get("curve", "linear"))
        require(curve in ("linear", "smooth"), "Expected linear or smooth profile")
        smooth = curve == "smooth"
        dz = pos[:, 2]
        delta = np.zeros_like(pos)
        if "knots" in step:
            delta += _profile(step["knots"], dz, 3, smooth)
        if "scale" in step:
            amount = _profile(step["scale"], dz, 2, smooth)-1.
            arm = pos[:, :2].copy()
            if "cap_mm" in step:
                # C1 arm for lateral scaling, linear up to half the cap.
                cap = number(step["cap_mm"], 1e-9)
                x = np.abs(arm[:, 0])
                u = np.clip(x/cap-.5, 0., 1.)
                arm[:, 0] = np.sign(arm[:, 0])*(np.minimum(x, .5*cap)+cap*u*(1.-.5*u))
            delta += (amount*arm) @ basis[:2]
        if "positive" in step or "negative" in step:
            span = number(step["blend_mm"], 1e-9) if "blend_mm" in step else self._scale(selected)
            for label, sign in (("positive", 1.), ("negative", -1.)):
                if label in step:
                    mix = falloff(span-sign*pos[:, 0], span, "smooth")
                    delta += mix[:, None]*_profile(step[label], dz, 3, smooth)
        weight = (1.-self.mask[idx])*number(step.get("strength", 1.), 1e-9, 1.)
        if "bounds_mm" in step:
            lo, hi = (number(x) for x in sequence(step["bounds_mm"], 2, 2))
            require(lo < hi, "Expected increasing bounds_mm")
            width = (number(step["fade_mm"], 0.) if "fade_mm" in step
                     else min(.25*(hi-lo), self._scale(selected)*self.reach))
            inside = np.minimum(dz-lo, hi-dz)
            weight *= (falloff(width-inside, width, "smooth") if width else inside >= 0.)
        if "center_mm" in step or "radius_mm" in step:
            center = vector(step["center_mm"]) if "center_mm" in step else origin
            r = step["radius_mm"] if "radius_mm" in step else self.reach*self._scale(selected)
            r = vector(r) if isinstance(r, list) else number(r, 1e-9)
            require(np.all(r > 0), "Expected positive field radii")
            distance = np.linalg.norm(((p[idx]-center) @ basis.T)/r, axis=1)
            weight *= falloff(distance, 1., "smooth")
        hit = weight > 0
        move = idx[hit]
        require(len(move), "No point inside field falloff")
        rounds = integer(step.get("smooth_iterations", 0), 0, 32)
        delta = delta[hit]
        if rounds:
            delta = self._smooth_offsets(move, delta, rounds)
        delta *= weight[hit, None]
        cores = self.c.empty()
        for label in sequence(step.get("rigid", []), 64, 0):
            members = np.flatnonzero(self.regions[label])
            bad = np.flatnonzero(~np.isin(members, move) | (self.mask[members] > 0) | cores[members])
            if len(bad):
                i = members[bad[0]]
                cause = ("overlaps another rigid core" if cores[i] else "protected or outside field")
                raise ValueError(f"Rigid group {label} point {i} {cause}")
            rows = np.searchsorted(move, members)
            delta[rows] = delta[rows].mean(0)
            cores[members] = True
        require(np.any(delta), "No effective field displacement")
        return idx, move, p[move]+delta, dict(curve=curve, smooth_iterations=rounds,
                                             follow_core=np.flatnonzero(cores).tolist())

    def _transfer(self, p, step):
        fields(step, ["pairs"] if "pairs" in step else ["source", "region"], ["max_gap_mm", "replace"])
        ref = self.c.p
        if "pairs" in step:
            pairs = sequence(step["pairs"], 100000)
            seen = set()
            for pair in pairs:
                a, b = sequence(pair, 2, 2)
                integer(a, 0, self.c.n-1)
                integer(b, 0, self.c.n-1)
                require(b not in seen, f"Duplicate transfer target {b}")
                seen.add(b)
            src, dst = np.array(pairs, int).T
            candidates = src
        else:
            candidates = np.flatnonzero(self.regions[step["source"]])
            dst = np.flatnonzero(self.regions[step["region"]])
        overlap = np.intersect1d(candidates, dst)
        if len(overlap):
            raise ValueError(f"Overlapping transfer groups at {overlap[0]}")
        bad = np.flatnonzero(~self.domain[dst] | (self.mask[dst] > 0))
        if len(bad):
            raise ValueError(f"Protected transfer target {dst[bad[0]]}")
        if "pairs" not in step:
            src = _nearest(ref, candidates, dst)
        gap = np.linalg.norm(ref[dst]-ref[src], axis=1)
        if "max_gap_mm" in step or "pairs" not in step:
            limit = (number(step["max_gap_mm"], 0.) if "max_gap_mm" in step
                     else self.reach*self._scale(self.regions[step["region"]]))
            far = np.flatnonzero(gap > limit+1e-10)
            if len(far):
                i = far[0]
                raise ValueError(f"Transfer {src[i]} to {dst[i]} gap {gap[i]:.6g} exceeds {limit:.6g} mm")
        offset = p[src]-ref[src]
        require(np.any(offset), "No source displacement for transfer")
        replace = step.get("replace", False)
        require(type(replace) is bool, "Expected boolean replace")
        target = ref[dst]+offset
        conflicts = np.flatnonzero(np.any(p[dst] != ref[dst], 1) &
                                   np.any(abs(target-p[dst]) > 1e-9, 1))
        if len(conflicts) and not replace:
            i = conflicts[0]
            raise ValueError(f"Transfer {src[i]} to {dst[i]} conflicts with prior displacement")
        return np.union1d(src, dst), dst, target, dict(paired=len(dst), replaced=len(conflicts),
                                                      max_gap_mm=float(gap.max()))

    def _calculate(self, p, step):
        kind, key = name(step.pop("kind")), step.pop("id")
        if kind == "field":
            return self._field(p, step)
        if kind == "transfer":
            return self._transfer(p, step)
        if kind == "exact":
            fields(step, ["deltas"])
            idx, delta = _pairs(step["deltas"], self.c.n)
            require(self.domain[idx].all() and not self.mask[idx].any(),
                    "Exact displacement would bypass protection or a soft mask")
            return idx, idx, p[idx]+delta, {}
        if kind in ("align", "arc_relax", "smooth", "width"):
            return self._line(p, step, kind)
        if kind == "project":
            return self._sheet(p, step)
        if kind in ("grab", "slide", "relax", "follow"):
            step = dict(controls=[dict(step, kind=kind, id=key)])
        else:
            require(kind == "brush", "Unknown edit operation")
        return self._brush(p, step)

    def _check(self, p, idx, target, limit, groups):
        c = self.c
        require(self.domain[idx].all() and np.isfinite(target).all(), "Protection or numeric failure")
        distance = np.linalg.norm(target-p[idx], axis=1)
        peak = float(distance.max(initial=0.))
        if peak > limit+1e-10:
            raise ValueError(f"Step displacement {peak:.6g} exceeds {limit:.6g} mm at point {idx[distance.argmax()]}")
        total = np.linalg.norm(target-c.p[idx], axis=1)
        if total.max(initial=0.) > self.limit+1e-10:
            i = total.argmax()
            raise ValueError(f"Batch displacement limit exceeded at point {idx[i]}: {total[i]:.6g} > {self.limit:.6g} mm")
        moved = idx[np.any(target != p[idx], axis=1)]
        stretch_error = None
        p[idx] = target
        if len(moved):
            hit = self.edges(moved)
            a, b = c.e[hit].T
            before = c.lengths[hit]
            require((before > 1e-10).all(), "Collapsed incident edge")
            ratio = np.linalg.norm(p[a]-p[b], axis=1)/before
            bad = np.flatnonzero((ratio > self.stretch) | (ratio*self.stretch < 1.))
            if len(bad):
                i = bad[0]
                stretch_error = f"Edge {a[i]} to {b[i]} length ratio {ratio[i]:.6g}"
            faces = self.faces(moved)
            if len(faces):
                loops = c.loops[_ranges(c.starts[faces], c.counts[faces])]
                stops = np.cumsum(c.counts[faces])
                starts = np.r_[0, stops[:-1]]
                nxt = np.roll(loops, -1)
                nxt[stops-1] = loops[starts]

                def normal(x):
                    return np.add.reduceat(np.cross(x[loops], x[nxt]), starts, axis=0)

                bad = np.flatnonzero(np.sum(normal(c.p)*normal(p), axis=1) <= 0.)
                if len(bad):
                    raise ValueError(f"Collapsed or overturned face {faces[bad[0]]}")
        for group, members in groups.items():
            offset = p[members]-c.p[members]
            bad = np.flatnonzero(np.any(np.abs(offset-offset[0]) >= 1e-8, 1))
            if len(bad):
                raise ValueError(f"Rigid group distorted across steps: {group} at points "
                                 f"{members[0]} and {members[bad[0]]}")
        if stretch_error:
            raise _Stretch(stretch_error)
        return peak, moved

    def _test(self, p, entry, limit, groups):
        """Roll back even a failed edge/face or rigid test before another trial."""
        before = p[entry.write]
        try:
            return self._check(p, entry.write, entry.after, limit, groups)
        finally:
            p[entry.write] = before

    def _context(self, entry, groups):
        """Geometry that can change a constraint decision, including untouched neighbors."""
        c, idx = self.c, entry.write
        faces = self.faces(idx)
        loops = c.loops[_ranges(c.starts[faces], c.counts[faces])]
        rows = [entry.read, c.e[self.edges(idx)].ravel(), loops]
        for members in groups.values():
            if np.isin(members, idx).any():
                rows.append(members)
        return np.unique(np.concatenate(rows))

    def _compute(self, p, step, key):
        op = deepcopy(step)
        op.pop("max_mm", None)
        read, idx, result, meta = self._calculate(p, op)
        if self.mirror_x:
            # Mirror a single solved step, before safety tests, cache and dependent steps.
            held = set(step.get("anchors", []))
            if "path" in step:
                held.update(set(step["path"]) - set(idx))
            if step["kind"] == "width":
                held.update(step["peer"])
            if step["kind"] in ("transfer", "project"):
                held.update(set(read) - set(idx))
                if step["kind"] == "transfer" and "source" in step:
                    held.update(np.flatnonzero(self.regions[step["source"]]))
            if step["kind"] in ("exact", "align", "transfer"):
                held.update(idx[np.all(result == p[idx], axis=1)])
            idx, delta = symmetry.mirror(self.c, idx, result - p[idx], self.domain,
                                         self.mask, list(held), rigid=meta.get("follow_core", ()))
            result = p[idx] + delta
            read = np.union1d(read, idx)
            if meta.get("follow_core"):
                rigid = meta["follow_core"]
                peers = symmetry.partners(self.c)[rigid]
                require((peers >= 0).all(), "Unresolved rigid X mirror")
                meta["follow_core"] = np.union1d(rigid, peers).tolist()
        return _Cached(key, read, p[read], idx, result, meta)

    def _adjust(self, p, step, key, minimum, limit, groups, reason):
        # Re-run this step, including interpolation and repeated line iterations,
        # on its original input. Scaling the final displacement is not equivalent.
        default = self.strength if step["kind"] in ("smooth", "arc_relax") else 1.
        original = number(step.get("strength", default), 1e-9, 1.)

        def trial(fraction):
            proposal = dict(step, strength=original*fraction)
            entry = self._compute(p, proposal, key)
            peak, moved = self._test(p, entry, limit, groups)
            require(len(moved), "No effective displacement after strength adjustment")
            return entry, peak, moved

        low, high = max(minimum, 1e-9/original), 1.
        try:
            trial(low)
        except _Stretch as exc:
            raise ValueError(f"{reason} (minimum {minimum:g} still fails: {exc})") from exc
        for _ in range(7):
            mid = (low+high)*.5
            try:
                trial(mid)
            except _Stretch:
                high = mid
            else:
                low = mid
        # Leave a small margin for coordinate quantization without crossing the floor.
        fraction = max(minimum, 1e-9/original, low*.995)
        entry, peak, moved = trial(fraction)
        entry.read = self._context(entry, groups)
        entry.before = p[entry.read]
        entry.groups = frozenset(groups)
        entry.adjustment = dict(id=step["id"], kind=step["kind"], original=original,
                                adjusted=original*fraction, minimum=minimum, cause=reason)
        return entry, peak, moved

    def _lookup(self, p, label, key, minimum, groups):
        match = None
        for store in (self.partial, self.cache):
            entry = store.get(label)
            if entry is None or entry.key != key:
                continue
            if entry.adjustment and (entry.adjustment["minimum"] != minimum or
                                     entry.groups != groups.keys()):
                continue
            if np.array_equal(p[entry.read], entry.before):
                # An adjusted result also matches the current constraint context.
                # A raw hit from the other store might need fitting all over again.
                if entry.adjustment:
                    return entry
                match = entry
        return match

    def _mark_blocked(self, blocked, step, entry):
        """Conservative write sets for failed or transitively dependent operations."""
        if entry is not None and not blocked[entry.read].any():
            # In particular, a failed localized brush needn't block a distant one.
            blocked[entry.write] = True
            return
        try:
            kind = step["kind"]
            if kind == "exact":
                blocked[ids([row[0] for row in step["deltas"]], self.c.n)] = True
            elif kind in ("align", "arc_relax", "smooth", "width"):
                blocked[ids(step["path"], self.c.n)] = True
            elif kind == "transfer" and "pairs" in step:
                blocked[ids([pair[1] for pair in step["pairs"]], self.c.n)] = True
            elif kind in ("field", "project", "transfer", "relax", "grab"):
                blocked |= self.regions[step["region"]] & self.domain
            else:
                # A brush frontier can grow on the edited shape.
                blocked |= self.domain
        except (TypeError, ValueError, KeyError, IndexError):
            blocked |= self.domain

        if self.mirror_x:
            peers = symmetry.partners(self.c)[blocked]
            blocked[peers[peers >= 0]] = True

    def solve(self, steps, *, adapt=None):
        """Re-evaluate an ordered list, retaining unchanged independent steps by ID."""
        c = self.c
        indexed = {}
        for step in sequence(steps, 256, 0):
            require(isinstance(step, dict), "Expected a step object")
            label = name(step.get("id"))
            require(label not in indexed, f"Duplicate step {label}")
            indexed[label] = step
        policy = _policy(indexed, adapt)
        p, owners = c.p.copy(), np.full(c.n, -1, dtype=int)
        covered, overlap, split, rigid = (c.empty() for _ in range(4))
        pending, stats, budget = {}, [], 0
        rigid_groups = {}
        failure, blocked = None, c.empty()
        for label, step in indexed.items():
            old = None
            try:
                key = json.dumps(step, allow_nan=False, sort_keys=True, separators=(",", ":"))
                limit = number(step.get("max_mm", self.limit), 1e-9)
                minimum = policy.get(label)
                groups = rigid_groups.copy()
                for op in (step["controls"] if step["kind"] == "brush" else [step]):
                    require(isinstance(op, dict), "Expected brush control")
                    names = ([op["region"]] if op["kind"] == "follow" else
                             op.get("rigid", []) if op["kind"] == "field" else [])
                    for group in names:
                        if group not in groups:
                            groups[group] = np.flatnonzero(self.regions[group])
                old = self._lookup(p, label, key, minimum, groups)
                cached = old is not None
                if not cached:
                    old = self._compute(p, step, key)
                budget += len(old.read)+len(old.write)
                require(budget <= 4_000_000, "Narrow batch dependency footprint")
                if failure and blocked[self._context(old, groups)].any():
                    self._mark_blocked(blocked, step, old)
                    continue
                # Even a cache hit must pass the current neighbor and rigid checks.
                try:
                    peak, moved = self._test(p, old, limit, groups)
                except _Stretch as exc:
                    if minimum is None:
                        raise
                    previous = len(old.read)+len(old.write)
                    old, peak, moved = self._adjust(p, step, key, minimum, limit, groups, str(exc))
                    cached = False
                    budget += len(old.read)+len(old.write)-previous
                    require(budget <= 4_000_000, "Narrow batch dependency footprint")
                idx = old.write
                p[idx] = old.after
                rigid_groups = groups
                pending[label] = old
                if failure:
                    continue
                deps = [stats[i]["id"] for i in np.unique(owners[old.read]) if i >= 0]
                owners[moved] = len(stats)
                overlap[idx] |= covered[idx]
                covered[idx] = True
                for target, k in ((rigid, "follow_core"), (split, "split"), (overlap, "overlap")):
                    target[old.meta.get(k, [])] = True
                detail = {k: v for k, v in old.meta.items() if k not in ("follow_core", "split", "overlap")}
                stats.append(dict(id=label, kind=step["kind"], cached=cached, depends_on=deps,
                                  covered=len(idx), moved=len(moved), peak_mm=peak, **deepcopy(detail)))
            except (TypeError, ValueError, KeyError, IndexError, ArithmeticError) as exc:
                if failure is None:
                    failure = f"{self.part} / {label}: {exc}"
                self._mark_blocked(blocked, step, old)
                if budget > 4_000_000 or blocked[self.domain].all():
                    break
        if failure:
            self.partial = pending
            raise SolveError(failure, indexed, pending)
        self.cache = pending
        self.partial = {}
        report = dict(steps=stats, part=self.part, local_edge_mm=self.edge, symmetry_x=self.mirror_x,
                      adjustments=[dict(x.adjustment) for x in pending.values() if x.adjustment],
                      max_mm=self.limit, max_stretch=self.stretch, trace={},
                      requested_count=int(self.allow.sum()),
                      masked=int(((self.mask > 0) & self.domain).sum()))
        for k, mask in dict(allowed=self.domain, fixed_inside=self.allow & self.fixed,
                            covered=covered, moved=np.any(p != c.p, axis=1),
                            overlap=overlap, split=split, follow_core=rigid).items():
            report[k] = np.flatnonzero(mask).tolist()
        return p-c.p, self.domain.copy(), report
