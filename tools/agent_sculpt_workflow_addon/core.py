"""Local editing context. No process control, filesystem actions or operators here."""
from __future__ import annotations

import hashlib
import json
import bpy
import numpy as np
from . import identity, selection


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                      allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def read(items, prop, shape=1, dtype=np.int32):
    a = np.empty(len(items) * shape, dtype=dtype)
    if len(a):
        items.foreach_get(prop, a)
    return a.reshape(-1, shape) if shape != 1 else a


def coords(items):
    a = read(items, "co", 3, np.float32)
    if not np.isfinite(a).all():
        raise ValueError("Mesh contains non-finite coordinates")
    return a


def millimeters():
    return 1000.0 * bpy.context.scene.unit_settings.scale_length


def context():
    s = bpy.context.scene
    return dict(scene=s.name, view_layer=bpy.context.view_layer.name, frame=s.frame_current,
                subframe=s.frame_subframe, mm_per_unit=millimeters(),
                engine=s.render.engine, unit_system=s.unit_settings.system)


def bounds(obj):
    if not len(obj.data.vertices):
        return None
    a = np.array(obj.matrix_world, dtype=np.float64)
    p = coords(obj.data.vertices) @ a[:3, :3].T + a[:3, 3]
    return (np.stack([p.min(0), p.max(0)]) * millimeters()).tolist()


def inventory():
    return [dict(object=o.name, visible=o.visible_get(), mesh=o.data.name, mesh_users=o.data.users,
                 vertices=len(o.data.vertices), faces=len(o.data.polygons), world_bounds_mm=bounds(o),
                 keys=len(o.data.shape_keys.key_blocks) if o.data.shape_keys else 0,
                 selected=o.select_get(), linked=bool(o.library or o.data.library))
            for o in bpy.context.view_layer.objects if o.type == "MESH"]


def target(name):
    obj = bpy.context.view_layer.objects.get(name)
    if not obj or obj.type != "MESH" or obj.mode != "OBJECT":
        raise ValueError("Expected an exact mesh name in Object mode on the saved view layer")
    return obj


def snapshot(obj):
    ident = identity.snapshot(obj)
    world = np.array(obj.matrix_world, dtype=np.float64)
    if not np.isfinite(world).all() or abs(np.linalg.det(world[:3, :3])) < 1e-15:
        raise ValueError("A finite, invertible object transform is required")
    mesh = obj.data
    return dict(identity=ident, world_bounds_mm=bounds(obj), visible=obj.visible_get(),
                materials=[s.name for s in obj.material_slots],
                groups=[g.name for g in obj.vertex_groups],
                selected_count=mesh.total_vert_sel if mesh.is_editmode else
                    int(read(mesh.vertices, "select", dtype=np.bool_).sum()),
                attributes=[[a.name, a.domain, a.data_type] for a in mesh.attributes],
                modifiers=[dict(name=m.name, type=m.type, viewport=m.show_viewport, render=m.show_render)
                           for m in obj.modifiers],
                protected="Stored topology, base position, attributes, UV, original keys, drivers, "
                          "rig, weights, materials, modifiers and dependencies. Evaluated motion is separate.")


def membership(obj, key, names):
    mesh = obj.data
    selected = np.zeros(len(mesh.vertices), dtype=bool)
    if key == "group":
        for name in names:
            g = obj.vertex_groups.get(name)
            if not g:
                raise ValueError("Missing protected group: " + name)
            idx = g.index
            selected |= np.fromiter((any(vg.group == idx and vg.weight > 0 for vg in v.groups)
                                     for v in mesh.vertices), bool, len(selected))
    elif key == "material":
        slots = [s.name for s in obj.material_slots]
        if any(slots.count(name) != 1 for name in names):
            raise ValueError("Missing or ambiguous material slot")
        matches = np.isin(read(mesh.polygons, "material_index"), [slots.index(n) for n in names])
        loops = read(mesh.loops, "vertex_index")
        dotted = np.repeat(matches, read(mesh.polygons, "loop_total"))
        selected[loops[dotted]] = True
    if not selected.any():
        raise ValueError("Empty protection domain: " + key)
    return selected


def locate(obj, spec, policy, *, hits=None):
    if not obj.visible_get() and not policy.get("acknowledge_hidden", "").strip():
        raise ValueError("Target hidden, use a visible snapshot or explain deliberate hidden targeting")
    s = dict(spec)
    s.setdefault("max_vertices", 50000)
    if s["kind"] == "image":
        if not hits:
            raise ValueError("No verified image hits")
        s.pop("marks")
        s.update(kind="seeds", indices=hits["seeds"])
    n = len(obj.data.vertices)
    if s["kind"] == "bounds":
        if "bounds_mm" not in s or {"indices", "group", "face_set"} & s.keys():
            raise ValueError("Bounds mode requires a closed local world-space box and no other seeds")
        matrix = np.array(obj.matrix_world)
        world = (coords(obj.data.vertices) @ matrix[:3, :3].T + matrix[:3, 3]) * millimeters()
        lo, hi = np.asarray(s["bounds_mm"])
        selected = np.flatnonzero(((world >= lo) & (world <= hi)).all(axis=1))
        if not 0 < len(selected) <= s["max_vertices"]:
            raise ValueError("Empty or excessive bounds selection")
        s.update(kind="indices", indices=selected.tolist())
    fixed = np.zeros(n, dtype=bool)
    domain = np.ones(n, dtype=bool)
    for field in ("fixed", "limit"):
        if field in s and any(i < 0 or i >= n for i in s[field]):
            raise ValueError("Index outside source topology: " + field)
    if "limit" in s:
        domain[:] = False
        domain[s["limit"]] = True
    fixed[s.get("fixed", [])] = True
    for key in ("group", "material"):
        if "fixed_" + key + "s" in policy:
            fixed |= membership(obj, key, policy["fixed_" + key + "s"])
        if "permitted_" + key in policy:
            name = policy["permitted_" + key]
            domain &= membership(obj, key, [name])
            if key == "material":
                # A vertex on both sides of a material boundary also affects the protected side.
                other = [sl.name for sl in obj.material_slots if sl.name != name]
                if other:
                    mesh = obj.data
                    forbidden = read(mesh.polygons, "material_index") != obj.material_slots.find(name)
                    domain[read(mesh.loops, "vertex_index")[np.repeat(forbidden, read(mesh.polygons, "loop_total"))]] = False
    if not domain.all():
        s["limit"] = np.flatnonzero(domain).tolist()
    s["fixed"] = np.flatnonzero(fixed).tolist()
    output = selection.resolve(obj, s)
    if output["stats"]["components"] > policy.get("max_components", 1):
        raise ValueError("Selection spans separate components, verify each intended island")
    if len(output["allowed"]) == n:
        raise ValueError("Whole-mesh change is outside this local workflow")
    if hits:
        if not set(hits["seeds"]) <= set(output["allowed"]):
            raise ValueError("One or more anchors were outside the protected domain")
        if (s.get("radius_mm", 0) or s.get("falloff_mm", 0)) and output["stats"]["domain_count"] >= n:
            raise ValueError("Image expansion needs an independent depth, group or part constraint")
    follow = []
    for name in policy.get("follow", []):
        if name == obj.name or name in (x["name"] for x in follow):
            raise ValueError("Expected separate unique follow objects")
        follow.append(identity.snapshot(target(name)))
    allowed = np.array(output["allowed"], dtype=int)
    a = np.array(obj.matrix_world)
    p = (coords(obj.data.vertices)[allowed] @ a[:3, :3].T + a[:3, 3]) * millimeters()
    details = {}
    if len(allowed) <= 8192:
        edges = read(obj.data.edges, "vertices", 2)
        active = np.zeros(n, bool)
        active[allowed] = True
        selected_edges = edges[active[edges].all(axis=1)]
        details = dict(indices=allowed.tolist(), world_mm=p.tolist(), edges=selected_edges.tolist(),
                       space="Original control cage, excluding pose and modifiers")
    return dict(selection=output, region_bounds_mm=np.stack([p.min(0), p.max(0)]).tolist(), patch=details,
                rest_fixed_count=n-len(allowed), follow=follow, image_hits=hits,
                footprint=digest({k: output[k] for k in ("core", "allowed", "fixed", "falloff", "weights")}),
                semantics="Only the declared seeds are screen hits. Additional vertices are a bounded surface "
                          "proposal. Outside is fixed. No symmetry. A follow object still needs motion checks.")


def mix_delta(obj, keys):
    """Raw relative-key deltas. Evaluated modifier output must be checked separately."""
    mesh = obj.data
    values = coords(mesh.vertices)
    if keys:
        data = mesh.shape_keys
        if not data or not data.use_relative:
            raise ValueError("Missing relative shape keys")
        base = coords(data.reference_key.data)
        values = base.copy()
        for name in keys:
            kb = data.key_blocks[name]
            if kb.relative_key != data.reference_key or kb.vertex_group:
                raise ValueError("Cannot assume a weighted key or a changed relative reference")
            if not kb.mute:
                values += (coords(kb.data) - base) * kb.value
    return values
