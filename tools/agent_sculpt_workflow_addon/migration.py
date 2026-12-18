"""Read-only eligibility for a trusted source stroke receipt and a single repair.

Use preflight with the unchanged *pre-stroke* basis, then assess with the bare
repair candidate. The caller binds input files and receipts, replays eligible
prefixes, and checks actual saved deltas and contacts independently. No output
of this module constitutes approval to re-index an arbitrary mesh.
"""
import numpy as np

from . import core, repair, strokes
from .repair_scan import Scan, block, digest, guard


def _require(value, reason):
    if not value:
        raise ValueError("migration: " + reason)


def _indices(value, n, *, empty=False):
    _require(isinstance(value, list) and (empty or len(value)) and
             all(type(x) is int and 0 <= x < n for x in value) and
             value == sorted(set(value)), "expected sorted unique source point IDs")
    return np.asarray(value, dtype=np.int32)


def _region(location, n):
    region = location["selection"]
    keys = ("core", "allowed", "fixed", "falloff", "weights")
    out = {k:region[k] for k in keys}
    _require(core.digest(out) == location["footprint"], "stale location footprint")
    allowed = _indices(out["allowed"], n)
    fixed = _indices(out["fixed"], n, empty=True)
    _indices(out["core"], n)
    _indices(out["falloff"], n, empty=True)
    _require(len(allowed) < n and not np.intersect1d(allowed, fixed).size and
             sorted(out["core"] + out["falloff"]) == out["allowed"],
             "selection conflicts with fixed points or bounds")
    weights = out["weights"]
    _require(isinstance(weights, list) and len(weights) == len(allowed) and
             all(type(w) in (float,int) and 0 < w <= 1 for w in weights),
             "missing or invalid location weights")
    return out


def _safe(check, n, limit, permit):
    _require(check["complete"] is True and check["vertices"] == n and
             not any(check[k] for k in ("outside","flips","degenerate","new_intersections","split_seams"))
             and 0 <= check["maximum_mm"] <= limit, "invalid stroke coverage or motion bound")
    _require(permit[_indices(check["moved"], n, empty=True)].all(), "layer escaped original location")


def _verify_repair(report):
    _require(report.get("receipt") == digest({k:v for k,v in report.items() if k != "receipt"}),
             "invalid repair receipt")
    ignored = {"signature", "receipt", "checks", "mapping", "after"}
    _require(report["signature"] == digest({k:v for k,v in report.items() if k not in ignored}),
             "invalid repair preview")
    mapping = report["mapping"]
    _require(report["checks"]["outside_changes"] == 0 and report["checks"]["original_vertex_order"]
             and report["checks"]["material_match"] and mapping["original_points"] == "identity"
             and not mapping["removed_vertices"] and mapping["old_point_count"] == report["before"]["vertices"]
             and mapping["affected_vertices"] == report["boundary"]["vertices"],
             "unproved repair correspondence")
    return mapping


def _mapping_rows(mapping, view, before):
    names = (("changed_faces", "removed_faces"), ("changed_edges", "removed_edges")) if before else (
             ("added_faces", "replaced_by"), ("added_edges", "edge_replacements"))
    for table, keys in zip((view.t, view.e), names):
        for key in keys:
            for row in mapping[key]:
                i = row["index"]
                _require(type(i) is int and 0 <= i < len(table) and
                         row["vertices"] == table[i].tolist(), "incorrect " + key)


class _Candidate:
    """repair.verify has already performed the full scan and validated these fields."""

    def __init__(self, obj, report):
        m = obj.data
        self.p = core.coords(m.vertices)
        self.n = len(self.p)
        self.t = core.read(m.loops, "vertex_index").reshape(-1,3)
        self.ei = core.read(m.loops, "edge_index").reshape(-1,3)
        self.e = core.read(m.edges, "vertices", 2)
        self.mat = core.read(m.polygons, "material_index")
        self.smooth = core.read(m.polygons, "use_smooth", dtype=bool)
        self.normals = core.read(m.corner_normals, "vector", 3, np.float32)
        self.uv = [uv.name for uv in m.uv_layers]
        self.buffers = {uv.name:core.read(uv.data, "uv", 2, np.float32) for uv in m.uv_layers}
        for name in ("sharp_edge", "uv_seam"):
            if name in m.attributes:
                self.buffers[name] = core.read(m.attributes[name].data, "value", dtype=bool)
        count = report["mapping"]["old_point_count"]
        _require(block(self.p[:count]) == report["before"]["attributes"]["position"],
                 "source position or point order changed")


def _incident(view, points):
    mask = np.zeros(view.n, bool)
    mask[points] = True
    return np.flatnonzero(mask[view.t].any(axis=1))


def _support(view, faces, mapping=None):
    """An ordered one-ring certificate, accounting for stable bridge compaction."""
    def remap(ids, kind):
        ids = ids.astype(np.int64)
        if mapping is None:
            return ids
        removed = sorted(item["index"] for item in mapping["removed_"+kind])
        return ids - np.searchsorted(removed, ids)
    tr = view.t[faces]
    ei = view.ei[faces]
    corners = (faces[:,None]*3 + np.arange(3)).ravel()
    points = np.unique(tr)
    edges = np.unique(ei)
    cert = dict(faces=block(remap(faces,"faces")), triangles=block(tr),
                edge_indices=block(remap(ei,"edges")), edges=block(view.e[edges]),
                points=block(view.p[points]), material=block(view.mat[faces]),
                smooth=block(view.smooth[faces]), normals=block(view.normals[corners]),
                uv={name:block(view.buffers[name][corners]) for name in view.uv},
                edge_flags={k:block(view.buffers[k][edges]) for k in ("sharp_edge","uv_seam")
                            if k in view.buffers})
    return digest(cert)


def _risk(scan, report, domain, movement):
    """Freeze the whole old domain, its incident faces and coincident seam copies.
    Test every incident face independently against the expanded world patch box.
    """
    mapping = report["mapping"]
    touched = _indices(mapping["affected_vertices"], scan.n)
    physical = np.zeros(scan.n, bool)
    physical[scan.w[touched]] = True
    if physical[scan.w[domain]].any():
        return "repair_domain", None
    faces = _incident(scan, domain)
    if not len(faces) or not np.isin(domain, scan.t[faces]).all():
        return "unsupported_surface", None
    if physical[scan.w[scan.t[faces]]].any():
        return "repair_neighborhood", None
    window = scan.coords(touched)
    padding = movement + report["proximity"]["clearance_mm"]
    lo, hi = window.min(axis=0)-padding, window.max(axis=0)+padding
    for i in range(0, len(faces), 65536):
        tri = scan.coords(scan.t[faces[i:i+65536]])
        if ((tri.max(axis=1) >= lo) & (tri.min(axis=1) <= hi)).all(axis=1).any():
            return "motion_near_repair", None
    return None, _support(scan, faces, mapping)


_FIELDS = ("id","op","domain","moved","before_sha256","after_sha256","weights_sha256",
           "maximum_mm","accumulated_mm")
_OPS = {"move","normal","offsets","smooth","taper"}


def _reconstruct(obj, base, state, selection, region, recipe, item):
    # Never dispatch native operators. For these five operations _one writes
    # only state (a temporary position array), not any Blender data block.
    _require(recipe["op"] in _OPS, "unverified operation")
    actual = strokes._one(obj, base, state, selection, region, recipe, None, 0)
    return all(actual[k] == item[k] for k in _FIELDS)


def _handoff(scan, record, transfer, permit, limit):
    _safe(record["check"], scan.n, limit, permit)
    _require(record["name"] == transfer["name"] and record["check"]["moved"] == transfer["indices"],
             "handoff is not for this layer")
    ids = _indices(transfer["indices"], scan.n)
    delta = np.asarray(transfer["deltas"], dtype=float)
    _require(delta.shape == (len(ids),3) and np.isfinite(delta).all() and permit[ids].all(),
             "invalid layer deltas")
    pos = scan.p.copy()
    pos[ids] = scan.p[ids].astype(float) + delta
    _require(np.array_equal(pos[ids].astype(float)-scan.p[ids],delta) and
             block(pos) == record["stored_sha256"], "old stored coordinates mismatch")
    linear = np.asarray(scan.state["matrix"], dtype=float)[:3,:3]
    length = np.linalg.norm(delta @ linear.T, axis=1) * (1000. * scan.state["scale_length"])
    _require(np.min(length) > 0 and length.max() <= limit and
             np.isclose(length.max(), record["check"]["maximum_mm"], rtol=1.e-9, atol=1.e-10),
             "unreliable displacement bound")


def _preflight(source_obj, report, old, location, layers, selection, max_mm):
    mapping = _verify_repair(report)
    guard(source_obj)
    source = Scan(source_obj)
    _require(source.state == report["before"], "wrong source or changed pre-repair data")
    _mapping_rows(mapping,source,True)
    region = _region(location, source.n)
    if "footprint" in old:
        _require(old["footprint"] == location["footprint"], "mismatched historical footprint")
    permit = np.zeros(source.n, bool)
    permit[region["allowed"]] = True
    recipes = old.get("recipe") if layers is None else layers
    if layers is not None and "recipe" in old:
        _require(layers == old["recipe"], "wrong recipe revision")
    records = old["layers"]
    _require(records and len(records) == len(old["handoff"]) and
             len({r["name"] for r in records}) == len(records), "ambiguous layer history")
    if recipes is not None:
        _require(isinstance(recipes,list) and len(records) == len(recipes), "recipe layer mismatch")
    if max_mm is not None:
        _require(type(max_mm) in (int,float) and 0 < max_mm <= 1.e6, "invalid maximum displacement")
    limit = max_mm if max_mm is not None else float("inf")
    _safe(old["summed_full"],source.n,limit,permit)
    _safe(old["saved_values"],source.n,limit,permit)
    entries = []
    for li, (record, transfer) in enumerate(zip(records, old["handoff"])):
        _handoff(source,record,transfer,permit,limit)
        layer = recipes[li] if recipes is not None else None
        raw = record["strokes"]
        _require(raw and len({r["id"] for r in raw}) == len(raw), "ambiguous stroke history")
        if layer is not None:
            _require(layer["name"] == record["name"] and len(layer["strokes"]) == len(raw)
                     and layer.get("strength",1.) == transfer["value"]
                     and (not layer.get("enabled",True)) == transfer["muted"], "layer settings mismatch")
        unsupported = (layer is None or selection is None or max_mm is None or
                       "guard" in transfer or "guard" in layer or bool(location.get("follow")))
        blocked = False
        state = source.p.copy()
        for si, rec in enumerate(raw):
            ids = _indices(rec["domain"], source.n)
            moved = _indices(rec["moved"], source.n)
            _require(np.isin(moved,ids).all() and permit[ids].all() and
                     0 < rec["maximum_mm"] <= 2*limit and 0 <= rec["accumulated_mm"] <= limit,
                     "invalid old stroke domain or range")
            stroke = layer["strokes"][si] if layer is not None else None
            if stroke is not None:
                _require(stroke["id"] == rec["id"] and stroke["op"] == rec["op"],
                         "misordered or mismatched stroke")
            item = {k:rec[k] for k in _FIELDS}
            item.update(layer=record["name"], layer_index=li, stroke_index=si, indices=rec["moved"])
            certificate = None
            if blocked:
                reason = "earlier_stroke_requires_redo"
            elif unsupported or rec["op"] not in _OPS:
                reason = "missing_independent_replay_proof"
            else:
                _require(_reconstruct(source_obj,source.p,state,selection,region,stroke,item),
                         "old stroke coordinate or weight mismatch")
                reason, certificate = _risk(source,report,ids,limit)
            blocked = blocked or reason is not None
            entries.append(dict(item=item, recipe=stroke, reason=reason, support=certificate))
        if not blocked:
            _require(block(state) == record["stored_sha256"], "old stroke sequence does not yield layer")
    proof = dict(version=1, repair_receipt=report["receipt"], old_receipt=digest(old),
                 footprint=location["footprint"], region=region, selection=selection,
                 max_mm=max_mm, entries=entries)
    proof["signature"] = digest(proof)
    return proof


def preflight(source_obj, repair_report, old_receipt, location, *, layers=None,
              selection=None, max_mm=None):
    """Prepare JSON evidence while the original basis is open, before layer creation."""
    try:
        return _preflight(source_obj, repair_report, old_receipt, location, layers, selection, max_mm)
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("migration: malformed source evidence") from exc


def _assess(obj, report, proof):
    mapping = _verify_repair(report)
    _require(proof["version"] == 1 and proof["repair_receipt"] == report["receipt"] and
             proof["signature"] == digest({k:v for k,v in proof.items() if k != "signature"}),
             "unrelated or changed preflight")
    checked = repair.verify(obj,report)
    current = _Candidate(obj,report)
    _mapping_rows(mapping,current,False)
    summaries, eligible, redo = [], [], []
    for entry in proof["entries"]:
        item = dict(entry["item"])
        li, si = item["layer_index"], item["stroke_index"]
        if si == 0:
            _require(len(summaries) == li, "layer continuity lost")
            summary = dict(name=item["layer"], eligible=[], redo=[])
            summaries.append(summary)
            positions = current.p.copy()
        _require(len(summaries) == li+1 and item["layer"] == summary["name"]
                 and len(summary["eligible"])+len(summary["redo"]) == si, "stroke continuity lost")
        reason = "earlier_stroke_requires_redo" if summary["redo"] else entry["reason"]
        if not reason:
            ids = np.asarray(item["domain"],dtype=np.int32)
            faces = _incident(current,ids)
            if not len(faces) or _support(current,faces) != entry["support"]:
                reason = "changed_local_surface"
            else:
                try:
                    matches = _reconstruct(obj,current.p,positions,proof["selection"],
                                           proof["region"],entry["recipe"],item)
                except ValueError:
                    matches = False
                if not matches:
                    reason = "candidate_replay_mismatch"
        item["reason"] = reason or "unchanged_surface_and_matching_delta"
        summary["redo" if reason else "eligible"].append(item["id"])
        (redo if reason else eligible).append(item)
    return dict(eligible=eligible, redo=redo, layers=summaries,
                footprint=proof["footprint"], old_receipt=proof["old_receipt"],
                repair_receipt=report["receipt"], candidate=checked["fingerprint"],
                scope="Eligibility only. Replay the retained layer prefixes and verify saved motion and contacts.")


def assess(candidate_obj, repair_report, preflight):
    """Return eligible stroke prefixes, with the remainder of each affected layer marked redo."""
    try:
        return _assess(candidate_obj, repair_report, preflight)
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("migration: malformed candidate evidence") from exc
