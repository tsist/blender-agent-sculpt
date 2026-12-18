"""Restricted topology patches. Caller owns the independent source/candidate files.

plan never writes. apply requires a current signature and commits a new Mesh to
the designated candidate only after all checks. verify takes a trusted apply
report and an independently reopened, unchanged topology candidate.
"""
import bpy
import numpy as np

from .repair_plan import prepare
from .repair_edit import edit, keep_indices, surviving
from .repair_scan import Scan, digest, guard, proximity, require


def plan(obj, spec, allowed):
    return prepare(obj, spec, allowed)[1]


def _rows(table, ids):
    return [dict(index=int(i), vertices=table[i].tolist()) for i in ids]


def _mapping(old, new, rec):
    ch = rec["changes"]
    splits = ch.get("splits", [])
    parents = [row["parent"] for row in splits]
    edges = [row["old_edge"] for row in splits]
    return dict(old_point_count=old.n, original_points="identity",
                affected_vertices=rec["boundary"]["vertices"],
                surviving_order="stable, subtract count of preceding removed indices",
                changed_faces=_rows(old.t, parents), replaced_by=_rows(new.t, parents),
                changed_edges=_rows(old.e, edges), edge_replacements=_rows(new.e, edges),
                removed_faces=_rows(old.t, ch.get("removed_faces", [])),
                removed_edges=_rows(old.e, ch.get("removed_edges", [])),
                removed_vertices=[], added_faces=_rows(new.t, range(old.nf, new.nf)),
                added_edges=_rows(new.e, range(old.ne, new.ne)),
                added_vertices=[dict(index=row["new_vertex"], coincident=row["coincident"],
                                     edge=[row["from_vertex"],row["to_vertex"]],
                                     fraction=row["fraction"]) for row in splits])


def _proof(old, new, rec):
    ch = rec["changes"]
    bridge = ch["kind"] == "bridge"
    hole = ch["kind"] == "hole"
    splits = ch.get("splits", [])
    n = len(splits)
    same = ["custom_normals", "material_sha256", "material_slots", "uv", "active_uv",
            "matrix", "scale_length", "object_properties_sha256", "mesh_properties_sha256",
            "multi_sha256", "winding_sha256", "loose_edges", "collapsed_edges", "zero_area",
            "geometric_points"]
    for k in same:
        require(old.state[k] == new.state[k], "changed protected field " + k)
    delta = dict(vertices=n, edges=n*2 - 3*bridge, faces=n + hole - 2*bridge,
                 boundary=-3*(n + hole), geometric_edges=-3*bridge,
                 raw_boundary=n - 3*hole, geometric_components=int(bridge), raw_components=int(bridge))
    for k, v in delta.items():
        require(new.state[k] - old.state[k] == v, "unexpected topology delta " + k)
    require(np.array_equal(old.w, new.w[:old.n]), "changed original point correspondence")
    keep = keep_indices(old, ch) if bridge else None
    permitted = {k:[] for k in old.buffers}
    edits = [row["loop"] for row in splits]
    for k in (".corner_vert", ".corner_edge", *old.uv):
        permitted[k] = edits
    permitted[".edge_verts"] = [row["old_edge"] for row in splits]
    pivots = ch["vertices"] if not n else sorted({row[k] for row in splits
            for k in ("from_vertex","to_vertex","opposite")})
    if n or ch.get("normal_witnesses"):
        permitted["custom_normal"] = np.flatnonzero(np.isin(old.t.ravel(), pivots))
    extra = sorted(set(new.buffers)-set(old.buffers))
    require(not set(old.buffers)-set(new.buffers), "lost attribute")
    for name in extra:
        require(name in {".select_vert",".select_poly",".select_edge","material_index","sharp_face"}
                and not new.buffers[name].any(), "unexpected new attribute " + name)
    delta_attributes = {}
    for name, data in old.buffers.items():
        baseline = surviving(old, keep, name) if bridge else data
        changed = new.buffers[name][:len(baseline)] != baseline
        if changed.ndim > 1:
            changed = changed.any(axis=1)
        where = np.flatnonzero(changed)
        require(not len(np.setdiff1d(where, permitted[name])), "outside attribute change: " + name)
        delta_attributes[name] = len(where)
    orig_n = old.normals[keep["CORNER"]] if bridge else old.normals
    normal_changed = np.flatnonzero((new.normals[:len(orig_n)] != orig_n).any(axis=1))
    require(np.isin(new.t.ravel()[normal_changed], pivots + list(range(old.n,new.n))).all(),
            "normal changed outside edited fans")
    normal_proof = {}
    if hole:
        require(new.t[-1].tolist() == ch["vertices"] and new.ei[-1].tolist() == ch["edges"],
                "wrong triangle or edge correspondence")
        require(new.mat[-1] == ch["material"] and new.smooth[-1] == ch["smooth"],
                "wrong fill material or shading")
        for name in old.uv:
            require(np.array_equal(new.buffers[name][-3:], ch["uv"][name]), "fill UV mismatch")
        if old.state["custom_normals"]:
            witnesses = ch["normal_witnesses"]
            refs = np.asarray([w["normal"] for w in witnesses])
            surviving_ids = permitted["custom_normal"]
            errors = np.linalg.norm(new.normals[surviving_ids].astype(float)-old.normals[surviving_ids], axis=1)
            fill_errors = np.linalg.norm(new.normals[-3:]-refs, axis=1)
            require(max(errors.max(), fill_errors.max()) <= .001, "hole fan normal drift")
            normal_proof = dict(surviving_max_chord=float(errors.max()), fill_max_chord=float(fill_errors.max()),
                                decoded_sha256=digest(new.normals[np.r_[surviving_ids,-3,-2,-1]].tolist()))
    deviations = []
    for row in splits:
        x, a, b, c, j, f, h = [row[k] for k in ("new_vertex", "from_vertex", "to_vertex",
                                                "opposite", "coincident", "parent", "new_face")]
        require(np.array_equal(new.p[x], old.p[j]) and set(new.t[f]) == {a,x,c} and
                new.t[h].tolist() == [x,b,c], "wrong T split")
        require(new.mat[h] == old.mat[f] and new.smooth[h] == old.smooth[f], "wrong split material")
        for name in old.uv:
            q, olduv, li = new.buffers[name], old.buffers[name], row["loop"]
            require(np.array_equal(q[li], row["uv"][name]) and np.array_equal(q[h*3], q[li]) and
                    np.array_equal(q[h*3+1], olduv[li]) and
                    np.array_equal(q[h*3+2], olduv[f*3+(li+1)%3]), "split UV mismatch")
        dot = new.normals_at([f,h]) @ old.normals_at([f])[0]
        deviations.append(float(np.degrees(np.arccos(np.clip(dot,-1,1))).max()))
        require(deviations[-1] < 1., "split exceeds face-normal deviation guard")
    patch_ids = [row["parent"] for row in splits] + list(range(old.nf, new.nf))
    scan = proximity(new, new.t[patch_ids].tolist(), rec["proximity"]["clearance_mm"], current=patch_ids)
    return dict(**normal_proof, delta=delta, old_attribute_changes=delta_attributes,
                new_zero_attributes=extra, changed_surviving_corner_normals=len(normal_changed),
                full_mesh_after=scan, outside_changes=0, uv_corner_error=0 if old.uv else None,
                split_max_normal_degrees=max(deviations, default=None),
                material_match=True, original_vertex_order=True)


def apply(obj, spec, allowed):
    require(isinstance(spec, dict) and "signature" in spec, "preview signature required")
    old, rec = prepare(obj, spec, allowed)
    source = obj.data
    candidate = source.copy()
    try:
        residual = edit(candidate, old, rec["changes"])
        new = Scan(obj, candidate)
        checks = _proof(old, new, rec)
        checks["custom_normal_chord"] = residual
        rec.update(mapping=_mapping(old, new, rec), checks=checks, after=new.state)
        rec["receipt"] = digest(rec)
        obj.data = candidate
        return rec
    except Exception:
        if obj.data == candidate:
            obj.data = source
        if candidate.users == 0:
            bpy.data.meshes.remove(candidate)
        raise


def verify(obj, report):
    """Verify stored buffers and recomputed topology, using a trusted pre-save receipt."""
    require(isinstance(report, dict) and report.get("receipt") ==
            digest({k:v for k,v in report.items() if k != "receipt"}), "invalid apply receipt")
    guard(obj)
    scan = Scan(obj)
    require(scan.state == report.get("after"), "reopened object differs from repair receipt")
    if report["changes"].get("normal_witnesses"):
        ids = np.flatnonzero(np.isin(scan.t.ravel(), report["changes"]["vertices"]))
        require(digest(scan.normals[ids].tolist()) == report["checks"]["decoded_sha256"],
                "reopened fan normals differ from repair receipt")
    ids = [item["index"] for item in report["mapping"]["added_faces"] +
           report["mapping"]["replaced_by"]]
    nearby = proximity(scan, scan.t[ids].tolist(), report["proximity"]["clearance_mm"], current=ids)
    require(nearby == report["checks"]["full_mesh_after"], "reopened contact check mismatch")
    return dict(ok=True, signature=report["signature"], fingerprint=scan.state["fingerprint"],
                vertices=scan.n, faces=scan.nf, proximity=nearby)
