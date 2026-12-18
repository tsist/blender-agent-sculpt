"""Control cage in world millimetres, with graph propagation and named regions.

Uses NumPy only. All domain masks are independent of Blender's edit selection.
The graph is restricted before measuring distance, not after flood fill.
"""
from functools import cached_property
import heapq
import math
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(value, required, optional=()):
    require(isinstance(value, dict), "Expected an object")
    missing, extra = set(required) - value.keys(), value.keys() - set(required) - set(optional)
    require(not missing, "Missing fields: " + ", ".join(sorted(missing)))
    require(not extra, "Unknown fields: " + ", ".join(sorted(extra)))


def number(x, low=-1e6, high=1e6):
    require(type(x) in (int, float) and low <= x <= high and math.isfinite(x),
            f"Expected a finite number in [{low}, {high}]")
    return float(x)


def integer(x, low, high):
    require(type(x) is int and low <= x <= high, f"Expected an integer in [{low}, {high}]")
    return x


def name(x):
    require(isinstance(x, str) and x == x.strip() and 0 < len(x) <= 200 and chr(0) not in x,
            "Expected a short nonempty exact name")
    return x


def sequence(x, high, low=1):
    require(isinstance(x, list) and low <= len(x) <= high, f"Expected {low} to {high} entries")
    return x


def vector(x):
    return np.array([number(v, -1e9, 1e9) for v in sequence(x, 3, 3)])


def ids(x, n):
    values = sequence(x, min(n, 100000))
    require(all(type(i) is int and 0 <= i < n for i in values), "Index out of bounds or not an integer")
    require(len(values) == len(set(values)), "Duplicate index")
    return np.asarray(sorted(values), dtype=np.int32)


def unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    require(np.all(np.isfinite(length)) and np.min(length) > 1e-12, "Zero or invalid direction")
    return v / length


def bounds(p):
    return [p.min(0).tolist(), p.max(0).tolist()] if len(p) else None


class Cage:
    """A single immutable cage. Faces are represented as flat loops and starts."""
    def __init__(self, xyz, edges, loops, starts, *, matrix=None, native_mask=None,
                 hidden=None, attributes=None, group=None):
        self.p = np.asarray(xyz, dtype=np.float64)
        self.n = len(self.p)
        self.e = np.asarray(edges, dtype=np.int32)
        self.loops = np.asarray(loops, dtype=np.int32)
        self.starts = np.asarray(starts, dtype=np.int32)
        self.matrix = np.eye(3) if matrix is None else np.asarray(matrix, dtype=float)
        require(0 < self.n and np.isfinite(self.p).all() and len(self.e) and len(self.starts),
                "Expected a finite control surface")
        self.attrs = attributes or {}
        self.group = group
        self.mask = np.zeros(self.n) if native_mask is None else np.asarray(native_mask, float)
        self.hidden = self.empty() if hidden is None else np.asarray(hidden, bool)
        require(np.all((self.mask >= 0) & (self.mask <= 1)), "Invalid native sculpt mask")

    def empty(self):
        return np.zeros(self.n, dtype=bool)

    def mark(self, indices):
        out = self.empty()
        out[indices] = True
        return out

    @cached_property
    def counts(self):
        return np.diff(np.r_[self.starts, len(self.loops)])

    @cached_property
    def lengths(self):
        return np.linalg.norm(self.p[self.e[:, 1]] - self.p[self.e[:, 0]], axis=1)

    @cached_property
    def normals(self):
        # Newell area vector per polygon, accumulated on the original vertices.
        q = self.p[self.loops]
        nxt = np.roll(q, -1, axis=0)
        nxt[self.starts + self.counts - 1] = q[self.starts]
        face = np.add.reduceat(np.cross(q, nxt), self.starts, axis=0)
        result = np.zeros_like(self.p)
        np.add.at(result, self.loops, np.repeat(face, self.counts, axis=0))
        size = np.linalg.norm(result, axis=1)
        return result / np.where(size > 1e-12, size, 1.)[:, None]

    @cached_property
    def graph(self):
        # Stable ordering and two arrays per undirected edge, no Python object per edge.
        src = self.e.ravel()
        order = np.argsort(src, kind="stable")
        starts = np.r_[0, np.cumsum(np.bincount(src, minlength=self.n))]
        return starts, src[order ^ 1], self.lengths[order // 2]

    def adjacent(self, i):
        starts, to, _ = self.graph
        return to[starts[i]:starts[i+1]]

    def faces_mask(self, selected, boundary):
        require(boundary in ("include", "inside"), "Unknown face boundary policy")
        chosen = np.repeat(selected, self.counts)
        result = self.mark(self.loops[chosen])
        if boundary == "inside":
            result[self.loops[~chosen]] = False
        return result

    def distance(self, seed, limit, domain, metric="surface"):
        require(metric in ("surface", "rings", "sphere"), "Unknown distance metric")
        require(len(seed) > 0 and domain[seed].all(), "Empty seed or seed outside propagation domain")
        distances = np.full(self.n, np.inf)
        distances[seed] = 0.
        if limit == 0:
            return distances
        if metric == "sphere":
            index = np.flatnonzero(domain)
            require(len(seed) * len(index) <= 30_000_000, "Sphere comparison too large, narrow the region")
            pts = self.p[index]
            best = np.full(len(pts), np.inf)
            for i in seed:
                best = np.minimum(best, np.linalg.norm(pts - self.p[i], axis=1))
            distances[index] = np.where(best <= limit, best, np.inf)
            return distances
        starts, to, lengths = self.graph
        queue = [(0., int(i)) for i in seed]
        heapq.heapify(queue)
        while queue:
            d, i = heapq.heappop(queue)
            if d > distances[i]:
                continue
            for k in range(starts[i], starts[i+1]):
                j = to[k]
                if not domain[j]:
                    continue
                nxt = d + (1. if metric == "rings" else lengths[k])
                if nxt <= limit and nxt < distances[j]:
                    distances[j] = nxt
                    heapq.heappush(queue, (nxt, int(j)))
        return distances


class Regions:
    """Resolve a named selection graph lazily, rejecting cycles and unresolvable labels."""
    def __init__(self, cage, specs):
        require(isinstance(specs, dict) and len(specs) <= 128, "Expected up to 128 named regions")
        require(cage.n * len(specs) <= 180_000_000, "Too many regions for this mesh")
        self.cage, self.specs, self.done, self.busy = cage, specs, {}, set()
        for label in specs:
            self[label]

    def __getitem__(self, label):
        label = name(label)
        if label in self.done:
            return self.done[label]
        require(label in self.specs, "Unknown region: " + label)
        require(label not in self.busy, "Cycle in region: " + label)
        self.busy.add(label)
        value = self.resolve(self.specs[label])
        require(value.any(), "Empty region: " + label)
        self.done[label] = value
        self.busy.remove(label)
        return value

    def resolve(self, spec):
        c = self.cage
        require(isinstance(spec, dict), "Region should be an object")
        kinds = {"ids", "box_mm", "union", "intersect", "difference", "selected", "face_set",
                 "faces", "material", "group", "mask_min", "grow"}
        selected = kinds.intersection(spec)
        require(len(selected) == 1, "Expected a single region operator")
        kind = selected.pop()
        value = spec[kind]
        extras = {"grow": ("within", "radius_mm", "rings", "metric"),
                  "group": ("threshold",), "face_set": ("boundary",), "faces": ("boundary",),
                  "material": ("boundary",)}
        fields(spec, [kind], extras.get(kind, ()))
        if kind == "ids":
            return c.mark(ids(value, c.n))
        if kind == "box_mm":
            lo, hi = (vector(x) for x in sequence(value, 2, 2))
            require((hi >= lo).all(), "Reversed region bounds")
            return ((c.p >= lo) & (c.p <= hi)).all(1)
        if kind in ("union", "intersect", "difference"):
            refs = sequence(value, 128, 2)
            out = self[refs[0]].copy()
            for ref in refs[1:]:
                if kind == "union":
                    out |= self[ref]
                elif kind == "difference":
                    out &= ~self[ref]
                else:
                    out &= self[ref]
            return out
        if kind == "grow":
            seed = np.flatnonzero(self[value])
            domain = self[spec["within"]] if "within" in spec else np.ones(c.n, bool)
            metric, reach = radius(spec)
            return np.isfinite(c.distance(seed, reach, domain, metric))
        if kind == "group":
            require(c.group is not None, "No vertex groups")
            return c.group(name(value), number(spec.get("threshold", 1e-6), 1e-12, 1))
        if kind == "mask_min":
            return c.mask >= number(value, 1e-12, 1)
        if kind == "selected":
            require(value is True and "selected" in c.attrs, "No stored selection")
            return c.attrs["selected"].copy()
        if kind == "faces":
            which = np.zeros(len(c.starts), bool)
            which[ids(value, len(c.starts))] = True
        elif kind == "face_set":
            require("face_set" in c.attrs, "No native face sets")
            which = c.attrs["face_set"] == integer(value, 1, 2147483647)
        else:
            slots = c.attrs.get("slots", [])
            require(slots.count(name(value)) == 1, "Unknown or ambiguous material")
            which = c.attrs["material"] == slots.index(value)
        return c.faces_mask(which, spec.get("boundary", "include"))

    def summary(self, include=True):
        out = {}
        total = 0
        for k, v in self.done.items():
            count = int(v.sum())
            out[k] = dict(count=count, bounds_mm=bounds(self.cage.p[v]))
            if include:
                total += count
                require(total <= 400000, "Too many resolved indices, use smaller regions")
                out[k]["ids"] = np.flatnonzero(v).tolist()
        return out


def radius(spec):
    mode = spec.get("metric", "surface")
    require(mode in ("surface", "rings", "sphere"), "Unknown metric")
    if mode == "rings":
        require("rings" in spec and "radius_mm" not in spec, "Rings require rings instead of radius_mm")
        return mode, integer(spec["rings"], 0, 2048)
    require("radius_mm" in spec and "rings" not in spec, "Missing radius_mm or unexpected rings")
    return mode, number(spec["radius_mm"], 0)
