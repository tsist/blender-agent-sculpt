"""Select real connected edges and build studio steps from one full query.

No mesh writes, clipboard, historical fits or model-specific vertex numbers.
The caller chooses the visible layer, endpoints, targets, protections and strength.
"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _index(i):
    _need(isinstance(i, (int, np.integer)) and not isinstance(i, bool), "Expected a vertex index")
    return int(i)


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _walk(edges):
    """Emit maximal unbranched paths, never inventing a link through a junction."""
    neighbors = defaultdict(list)
    for a, b in sorted(edges):
        neighbors[a].append(b)
        neighbors[b].append(a)
    used = set()
    starts = sorted(neighbors, key=lambda i: (len(neighbors[i]) == 2, i))
    for i in starts:
        for j in neighbors[i]:
            if _edge(i, j) in used:
                continue
            path = [i]
            while _edge(path[-1], j) not in used:
                used.add(_edge(path[-1], j))
                path.append(j)
                if j == i or len(neighbors[j]) != 2:
                    break
                u, v = neighbors[j]
                j = v if u == path[-2] else u
            yield path


def split_loop(loop, a, b):
    """Two real arcs from a to b. A closed path repeats only its first vertex."""
    ring = list(loop[:-1])
    _need(len(ring) >= 3 and loop[0] == loop[-1] and len(set(ring)) == len(ring),
          "Pick a simple closed boundary")
    _need(a in ring and b in ring and a != b, "Pick two distinct points on the loop")
    i = ring.index(a)
    rotated = ring[i:] + ring[:i] + [a]
    k = rotated.index(b)
    return rotated[:k+1], rotated[:k-1:-1]


class Plate:
    """Map a calibrated front (-Y) or side (+X) image without changing depth."""
    def __init__(self, calibration):
        self.axes = {("XZ", "-Y"): [0, 2], ("YZ", "+X"): [1, 2]}.get(
            (calibration["plane"], calibration["normal"]))
        _need(self.axes is not None, "Check orthographic view and handedness")
        self.origin = np.array(calibration["origin_mm"], float)
        self.pixel = np.array(calibration["origin_px"], float)
        scale = float(calibration["px_per_mm"])
        _need(self.origin.shape == self.pixel.shape == (2,) and scale > 0 and
              np.isfinite([*self.origin, *self.pixel, scale]).all(), "Invalid plate calibration")
        self.scale = np.array([scale, -scale])

    def px(self, xyz):
        return (np.asarray(xyz)[..., self.axes] - self.origin) * self.scale + self.pixel

    def mm(self, uv):
        return (np.asarray(uv) - self.pixel) / self.scale + self.origin

    def target(self, xyz, uv):
        p = np.array(xyz, dtype=float)
        _need(p.shape == (3,) and np.shape(uv) == (2,), "Expected one XYZ and one pixel pair")
        p[self.axes] = self.mm(uv)
        _need(np.isfinite(p).all(), "Invalid target")
        return p.tolist()


class Paths:
    @classmethod
    def load(cls, receipt):
        """Use a digest-checked report only while it still matches the active ledger."""
        from fit_strength import check_version, common
        reply = json.loads(Path(receipt).read_bytes())
        version = reply["input_version"]
        check_version(reply, version)
        ref = reply["report"]
        query = common.read_json(Path(ref["file"]), expected_sha256=ref["expected_sha256"])
        _need(query["input_version"] == version, "Query belongs to another version")
        return cls(query)

    @classmethod
    def batch(cls, receipt):
        """Read-only indexing for a 0.2.0 query. Never a studio version or signature."""
        from fit_strength import common
        r = json.loads(Path(receipt).read_bytes())
        data = r.get("data") or {}
        _need(r.get("ok") and r.get("command") == "sculpt.batch" and data.get("action") == "batch"
              and data.get("mode") == "query" and data.get("blocked") == [], "Expected a usable batch query")
        ref = data["report"]
        record = common.read_json(Path(ref["file"]), expected_sha256=ref["expected_sha256"])
        source = record["source"]
        result = record["result"]
        _need(record["action"] == "batch" and record["mode"] == "query"
              and record["build"] == common.BUILD and record["implementation_sha256"] == common.implementation()
              and record["object"] == result["snapshot"]["identity"]["name"]
              and data["target"] == result["target"] and not result["blocked"]
              and data["input_hashes"].get(source["file"]) == source["expected_sha256"],
              "Query is blocked, changed or from another build")
        common.validate_file(source)
        return cls(result)

    def __init__(self, query):
        detail, snap = query["detail"], query["snapshot"]
        V, F = detail["vertices"], detail["faces"]
        identity = snap["identity"]
        for rows, k in ((V, "vertices"), (F, "faces")):
            _need(len(rows) == identity[k] and all(row[0] == i for i, row in enumerate(rows)),
                  "Need full ordered detail, missing " + k)
        self.query = query
        self.p = np.array([r[1:4] for r in V], float)
        self.p.flags.writeable = False
        self.adj = [frozenset(r[9]) for r in V]
        self.materials = snap["materials"]
        self.slots = defaultdict(set)
        self.incident = defaultdict(list)
        for _, slot, _, face in F:
            self.slots[slot].update(face)
            for i, j in zip(face, face[1:] + face[:1]):
                _need(i != j and 0 <= i < len(V) and 0 <= j < len(V)
                      and j in self.adj[i] and i in self.adj[j], "Inconsistent mesh detail")
                self.incident[_edge(i, j)].append(slot)

    def ids(self, *slots, lo=None, hi=None, exclude=()):
        """Inclusive material membership and optional XYZ box, in world mm."""
        for slot in slots:
            _need(slot in self.slots, f"No faces in slot {slot}")
        chosen = (set().union(*(self.slots[k] for k in slots)) if slots else set(range(len(self.p))))
        chosen.difference_update(exclude)
        ids = np.array(sorted(chosen), dtype=int)
        for limit, op in ((lo, np.greater_equal), (hi, np.less_equal)):
            if limit is not None:
                _need(np.shape(limit) == (3,), "Expected XYZ box bound")
                ids = ids[op(self.p[ids], limit).all(axis=1)]
        return ids.tolist()

    def _ordered(self, rows):
        return sorted(rows, key=lambda row: (*self.p[sorted(set(row))].mean(axis=0), min(row)))

    def pieces(self, slot):
        """Connected components of the actual edges with faces in this material."""
        unseen = set(self.ids(slot))
        parts = []
        while unseen:
            todo = [min(unseen)]
            unseen.remove(todo[0])
            for i in todo:
                for j in self.adj[i] & unseen:
                    if slot in self.incident.get(_edge(i, j), ()):
                        todo.append(j)
                        unseen.remove(j)
            parts.append(sorted(todo))
        return self._ordered(parts)

    def seams(self, slot, peer=None):
        """Boundaries with another material, free edges, or both (default)."""
        _need(slot in self.slots, "Unknown slot")
        _need(peer in (None, "free") or peer != slot and peer in self.slots, "Unknown opposite slot")
        def eligible(face_slots):
            if slot not in face_slots:
                return False
            if peer == "free":
                return len(face_slots) == 1
            if peer is None:
                return len(face_slots) == 1 or any(s != slot for s in face_slots)
            return peer in face_slots
        return self._ordered(_walk(edge for edge, faces in self.incident.items() if eligible(faces)))

    def summary(self):
        """One pass over real edges. Membership describes the cage, not evaluated visibility."""
        neighbors, free = defaultdict(set), defaultdict(int)
        for faces in self.incident.values():
            if len(faces) == 1:
                free[faces[0]] += 1
            for index in set(faces):
                neighbors[index].update(set(faces)-{index})
        rows = []
        for slot in sorted(self.slots):
            ids = self.ids(slot)
            points = self.p[ids]
            parts = self.pieces(slot)
            rows.append(dict(slot=slot, name=self.materials[slot], vertices=len(ids),
                             bounds_mm=[points.min(0).round(3).tolist(), points.max(0).round(3).tolist()],
                             pieces=len(parts), sizes=[len(part) for part in parts[:10]],
                             neighbors=sorted(neighbors[slot]), free_edges=free[slot]))
        return rows

    def arc(self, name, path, *, targets=None, anchors=(), relax=0., smooth=0., iterations=1):
        """Emit align, spacing and curvature steps. The two ends stay fixed unless targeted."""
        path = [_index(i) for i in path]
        anchors = [_index(i) for i in anchors]
        _need(len(set(path)) == len(path) >= 2 and all(0 <= i < len(self.p) for i in path)
              and all(j in self.adj[i] for i, j in zip(path, path[1:])),
              "Use an open, connected, non-repeating arc")
        _need(len(set(anchors)) == len(anchors) and set(anchors) <= set(path), "Invalid anchors")
        _need(type(iterations) is int and 1 <= iterations <= 64, "Invalid iteration count")
        args = dict(path=path, anchors=anchors)
        out = []
        if targets:
            _need(set(targets) <= set(path)-set(anchors), "Invalid target or locked vertex")
            pairs = []
            for i, xyz in targets.items():
                point = np.asarray(xyz, float)
                _need(point.shape == (3,) and np.isfinite(point).all(), "Expected XYZ target in mm")
                pairs.append([_index(i), point.tolist()])
            out.append(dict(id=name+"-aim", kind="align", targets=pairs, **args))
        for kind, value in (("arc_relax", relax), ("smooth", smooth)):
            _need(0 <= value <= 1, "Strength must be in [0,1]")
            if value:
                _need(set(path[1:-1])-set(anchors), "No free interior points")
                out.append(dict(id=name+"-"+kind, kind=kind, strength=float(value),
                                iterations=iterations, **args))
        _need(out, "Specify a goal or smoothing strength")
        return out


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Inspect one current full query without starting Blender.")
    parser.add_argument("query", type=Path)
    parser.add_argument("--batch", action="store_true", help="Read a sculpt batch 0.2.0 receipt")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--seam", nargs=2, metavar=("SLOT", "SLOT_OR_free"))
    choice.add_argument("--pieces", type=int, metavar="SLOT")
    parser.add_argument("--xyz", action="store_true", help="Append world millimetres to each ordered ID")
    args = parser.parse_args()
    m = (Paths.batch if args.batch else Paths.load)(args.query)
    snap = m.query["snapshot"]
    if args.seam:
        a, b = args.seam
        parts = m.seams(int(a), "free" if b == "free" else int(b))
    elif args.pieces is not None:
        parts = m.pieces(args.pieces)
    else:
        if args.xyz:
            parser.error("Choose --seam or --pieces for positions")
        parts = None
    doc = dict(object=snap["identity"]["name"], position=snap["identity"]["hashes"]["position"],
               mode="batch" if args.batch else "studio", modifiers=snap["modifiers"])
    if parts is None:
        doc.update(materials=m.summary())
    else:
        doc["paths" if args.seam else "components"] = [
            [[i, *m.p[i].round(4).tolist()] for i in part] if args.xyz else part for part in parts]
    print(json.dumps(doc, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
