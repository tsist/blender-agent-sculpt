"""Map a saved Blender neutral mesh to a numerical cage. No selection or mode operators."""
from __future__ import annotations

import numpy as np
from agent_sculpt_workflow_addon import core, identity
from .mesh import Cage, Regions, fields, require, integer, name, sequence


def blockers(obj, snapshot):
    """Only a single local, neutral cage may be edited. Queries still show other inputs."""
    mesh, info = obj.data, snapshot["identity"]
    reasons = list(info["risks"])
    if not obj.visible_get() or obj.hide_select:
        reasons.append("hidden_or_unselectable")
    if mesh.users - int(mesh.use_fake_user) != 1 or obj.library or mesh.library:
        reasons.append("not_local_single_user")
    if obj.constraints or obj.animation_data or mesh.animation_data or obj.find_armature():
        reasons.append("animated_or_rigged")
    if obj.parent and obj.parent.type != "EMPTY":
        reasons.append("nonempty_parent")
    if np.linalg.det(np.array(obj.matrix_world)[:3, :3]) <= 0:
        reasons.append("nonpositive_transform")
    for m in obj.modifiers:
        if m.type not in {"SUBSURF", "MASK", "SOLIDIFY", "WEIGHTED_NORMAL",
                          "SMOOTH", "CORRECTIVE_SMOOTH", "TRIANGULATE", "BEVEL"}:
            reasons.append("unverified_modifier:" + m.type)
    keys = mesh.shape_keys
    if keys:
        if (len(keys.key_blocks) != 1 or not keys.use_relative or keys.animation_data or
                keys.library or keys.users != 1 or
                not np.array_equal(core.coords(keys.reference_key.data), core.coords(mesh.vertices))):
            reasons.append("expected_only_identical_relative_basis")
    return sorted(set(reasons))


def _attribute(mesh, key, domain, kind, dtype):
    entry = mesh.attributes.get(key)
    if not entry:
        return None
    require(entry.domain == domain and entry.data_type == kind, "Unexpected attribute type: " + key)
    return core.read(entry.data, "value", dtype=dtype)


def cage_from(obj):
    mesh = obj.data
    scale = core.millimeters()
    t = np.array(obj.matrix_world, float)
    xyz = (core.coords(mesh.vertices) @ t[:3, :3].T + t[:3, 3]) * scale
    edges = core.read(mesh.edges, "vertices", 2)
    loops = core.read(mesh.loops, "vertex_index")
    starts = core.read(mesh.polygons, "loop_start")
    mask = _attribute(mesh, ".sculpt_mask", "POINT", "FLOAT", np.float32)
    hidden = core.read(mesh.vertices, "hide", dtype=np.bool_)
    # Protect mixed boundaries as well. No hidden layer is implicitly unlocked.
    hidden[loops[np.repeat(core.read(mesh.polygons, "hide", dtype=np.bool_),
                           core.read(mesh.polygons, "loop_total"))]] = True
    hidden[edges[core.read(mesh.edges, "hide", dtype=np.bool_)].ravel()] = True
    attrs = dict(local_mm=core.coords(mesh.vertices).astype(float) * scale,
                 edit_mirror_x=bool(mesh.use_mirror_x),
                 selected=core.read(mesh.vertices, "select", dtype=np.bool_),
                 material=core.read(mesh.polygons, "material_index"),
                 slots=[s.name for s in obj.material_slots])
    fs = _attribute(mesh, ".sculpt_face_set", "FACE", "INT", np.int32)
    if fs is not None:
        attrs["face_set"] = fs

    def group(label, threshold):
        g = obj.vertex_groups.get(label)
        require(g is not None, "Missing vertex group: " + label)
        idx = g.index
        return np.fromiter((any(vg.group == idx and vg.weight >= threshold for vg in v.groups)
                            for v in mesh.vertices), bool, len(mesh.vertices))

    return Cage(xyz, edges, loops, starts, matrix=t[:3, :3] * scale, native_mask=mask,
                hidden=hidden, attributes=attrs, group=group)


def target_id(snapshot, source):
    return core.digest(dict(identity=snapshot["identity"], context=core.context(),
                            source_sha256=source["expected_sha256"]))


def query(c, spec):
    fields(spec, [], ["regions", "detail", "max_vertices", "face_groups", "protect", "symmetry_x"])
    region = Regions(c, spec.get("regions", {}))
    out = dict(regions=region.summary(), native_masked=int((c.mask > 0).sum()),
               hidden=int(c.hidden.sum()), selected=int(c.attrs["selected"].sum()),
               native_face_sets=np.unique(c.attrs.get("face_set", [])).tolist())
    if "symmetry_x" in spec:
        from .symmetry import enabled, partners
        if enabled(c, spec):
            table = partners(c)
            out["symmetry_x"] = dict(space="LOCAL_X", default=True,
                                     saved=c.attrs.get("edit_mirror_x"), partners=table.tolist(),
                                     unresolved=int((table < 0).sum()))
    if "face_groups" in spec:
        # Store reusable control-polygon IDs in the receipt, with no edit-mode
        # transition and no damage to the artist's native .sculpt_face_set layer.
        out["face_groups"] = {}
        for label in sequence(spec["face_groups"], 32):
            require(name(label) not in out["face_groups"], "Repeated face group")
            chosen = np.logical_and.reduceat(region[label][c.loops], c.starts)
            faces = np.flatnonzero(chosen)
            require(0 < len(faces) <= 100000, "No complete faces or excessive face group: " + label)
            out["face_groups"][label] = dict(faces=faces.tolist(), boundary="include")
        require(sum(len(group["faces"]) for group in out["face_groups"].values()) <= 400000,
                "Too many exported faces")
    if "protect" in spec:
        from .solver import protection
        config = spec["protect"]
        fields(config, ["allow"], ["masks", "fixed"])
        permit, locked, weight = protection(c, region, config)
        soft = np.flatnonzero(permit & ~locked & (weight > 0))
        out["protection"] = dict(allowed=np.flatnonzero(permit & ~locked).tolist(),
                                 fixed=np.flatnonzero(permit & locked).tolist(),
                                 samples=[[int(i), float(weight[i])] for i in soft])
    cap = integer(spec.get("max_vertices", 10000), 1, 30000)
    if "detail" not in spec:
        return out
    selected = region[spec["detail"]]
    rows = np.flatnonzero(selected)
    require(len(rows) <= cap, "Detail region too large, narrow the query or raise max_vertices")
    incident = np.flatnonzero(np.logical_or.reduceat(selected[c.loops], c.starts))
    require(len(incident) <= 120000, "Too many incident faces")
    face_ids = c.attrs.get("face_set")
    out["detail"] = dict(
        columns=["index", "x_mm", "y_mm", "z_mm", "nx", "ny", "nz", "mask", "hidden", "adjacent"],
        vertices=[[int(i), *c.p[i].tolist(), *c.normals[i].tolist(), float(c.mask[i]),
                   bool(c.hidden[i]), c.adjacent(i).tolist()] for i in rows],
        face_columns=["index", "material_slot", "face_set", "vertices"],
        faces=[[int(i), int(c.attrs["material"][i]), int(face_ids[i]) if face_ids is not None else None,
                c.loops[c.starts[i]:c.starts[i]+c.counts[i]].tolist()] for i in incident])
    return out


def quantize(c, original, displacement):
    """Change only the requested float32 rows. A matrix roundtrip can move untouched points."""
    target = original.copy()
    active = (displacement != 0).any(1)
    target[active] = original[active].astype(float) + displacement[active] @ np.linalg.inv(c.matrix).T
    require(np.isfinite(target).all(), "Nonfinite result")
    actual = (target.astype(float) - original) @ c.matrix.T
    return target, actual


def set_positions(obj, values, baseline):
    mesh = obj.data
    # Direct writes bypass Blender mirror editing. The solver already paired deltas.
    mesh.use_mirror_x = True
    mesh.vertices.foreach_set("co", values.ravel())
    if mesh.shape_keys:
        mesh.shape_keys.reference_key.data.foreach_set("co", values.ravel())
    mesh.update()
    import bpy
    bpy.context.view_layer.update()
    require(np.array_equal(values, core.coords(mesh.vertices)), "Control cage write mismatch")
    if mesh.shape_keys:
        require(np.array_equal(values, core.coords(mesh.shape_keys.reference_key.data)), "Basis mismatch")
    expected = identity.snapshot(obj)
    changed = identity.diff(baseline, expected)
    require(set(changed) <= {"position", "shape_keys"}, "Protected data changed: " + str(changed))
    return expected
