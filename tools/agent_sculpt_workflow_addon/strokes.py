"""Additive relative layers, with reproducible per-stroke control-cage operations."""
from __future__ import annotations

import hashlib
from pathlib import Path
import bpy
import numpy as np
from . import core, coverage, identity, selection, pose_guard


def _require(test, message):
    if not test:
        raise ValueError(message)


def _coords_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _unit(v):
    v = np.array(v, dtype=float)
    n = np.linalg.norm(v)
    _require(n > 1e-12 and np.isfinite(n), "Expected nonzero direction")
    return v/n


def _brush(obj, world, ids, stroke, directory):
    from . import native_brush, brush_visibility
    mesh = obj.data
    active = np.zeros(len(mesh.vertices), dtype=bool)
    active[ids] = True
    edges = core.read(mesh.edges, "vertices", 2)
    inside = active.copy()
    for _ in range(3):
        inside[edges[inside[edges].any(axis=1)].ravel()] = True
    starts = core.read(mesh.polygons, "loop_start")
    loop = core.read(mesh.loops, "vertex_index")
    faces = np.flatnonzero(np.logical_or.reduceat(inside[loop], starts))
    _require(0 < len(faces) <= 240000, "Empty or excessive brush patch")
    patch = [list(mesh.polygons[int(i)].vertices) for i in faces]
    order = sorted(set(i for row in patch for i in row))
    lookup = {i:j for j,i in enumerate(order)}
    _require(len(order) <= 120000 and all(i in lookup for i in ids), "Brush patch cannot represent the target")
    req = dict(vertices=(world[order]*.001).tolist(),
               faces=[[lookup[i] for i in row] for row in patch], indices=order,
               protected=sorted(set(order)-set(ids)), allowed=ids.tolist(), mask=stroke.get("mask", []),
               radius=stroke["radius_mm"]*.001, strength=stroke["strength"],
               brush=stroke["brush"], direction=stroke["direction"], normal=stroke["normal"],
               trajectory=(np.array(stroke["trajectory_mm"], float)*.001).tolist())
    visible = brush_visibility.Visibility(obj, world, faces, stroke)
    visible.path_check()
    result = native_brush.run(req, directory)
    _require(result["ok"] and result["deltas"], "Native brush not accepted: " + str(result["reason"]))
    delta = np.zeros((len(ids), 3))
    for index, x, y, z in result["deltas"]:
        visible.check_vertex(index)
        delta[ids.searchsorted(index)] = np.array([x, y, z])*1000
    return delta, dict(brush=result["evidence"], visibility=visible.evidence,
                       input_sha256=result["request_sha256"], evidence_dir=str(directory))


def _smooth(mesh, p, ids, s):
    # Freeze all external neighbours and the smoothstep weights.
    edges = core.read(mesh.edges, "vertices", 2)
    local = np.zeros(len(p), bool)
    local[ids] = True
    edges = edges[local[edges].any(axis=1)]
    a, b = np.vstack((edges, edges[:, ::-1])).T
    a, b = a[local[a]], b[local[a]]
    a = ids.searchsorted(a)
    count = np.bincount(a, minlength=len(ids))
    _require(count.min() >= 1, "Cannot smooth a loose vertex")
    original = p[ids].copy()
    for _ in range(s["iterations"]):
        dest = np.zeros_like(original)
        np.add.at(dest, a, p[b])
        p[ids] += (dest/count[:,None]-p[ids])*s["factor"]
    delta = p[ids]-original
    p[ids] = original
    return delta


def _normal(mesh, p, ids):
    # Area weighted normals on the current stroke state, with the source winding.
    tris = core.read(mesh.loop_triangles, "vertices", 3)
    mask = np.zeros(len(p), bool)
    mask[ids] = True
    tris = tris[mask[tris].any(axis=1)]
    a, b, c = p[tris].transpose(1,0,2)
    normals = np.cross(b-a, c-a)
    total = np.zeros((len(ids), 3), float)
    for col in tris.T:
        here = mask[col]
        np.add.at(total, ids.searchsorted(col[here]), normals[here])
    lengths = np.linalg.norm(total, axis=1)
    _require(lengths.min() > 1e-12, "Undefined normal at an allowed point")
    return total / lengths[:,None]


def _scope(obj, recipe, allowed, s):
    if "seeds" not in s:
        return np.array(allowed, int), 1.
    _require(set(s["seeds"]) <= set(allowed), "Stroke seed outside permitted points")
    spec = {k:v for k,v in recipe.items() if k in {"stop_seams","stop_sharp","stop_material","coincident"}}
    spec.update(kind="seeds", indices=s["seeds"], limit=allowed, falloff_mm=s.get("reach_mm", 0),
                max_vertices=len(allowed))
    sub = selection.resolve(obj, spec)
    _require(set(s["seeds"]) <= set(sub["allowed"]), "Stroke seed was protected")
    return np.array(sub["allowed"], int), np.array(sub["weights"])[:,None]


def _one(obj, base, positions, recipe, region, s, job, serial):
    kind = s["op"]
    ids, scale = _scope(obj, recipe, region["allowed"], s)
    weights = np.asarray(region["weights"])[np.searchsorted(region["allowed"], ids)][:,None]*scale
    world = np.array(obj.matrix_world, float) * core.millimeters()
    linear = world[:3,:3]
    points = positions.astype(float) @ linear.T + world[:3,3]
    p = points[ids]
    extra = {}
    if kind == "move":
        delta = np.array(s["delta_mm"], float)
    elif kind == "normal":
        delta = _normal(obj.data, points, ids) * s["distance_mm"]
    elif kind == "offsets":
        index = np.array([row["index"] for row in s["points"]], int)
        _require(np.isin(index, ids).all(), "Displacement outside stroke domain")
        delta = np.zeros_like(p)
        delta[np.searchsorted(ids, index)] = [row["delta_mm"] for row in s["points"]]
    elif kind == "smooth":
        delta = _smooth(obj.data, points, ids, s)
    elif kind == "taper":
        axis = _unit(s["axis"])
        radial = p - np.asarray(s["origin_mm"])
        delta = -s["reduction"]*(radial-np.outer(radial @ axis, axis))
    elif kind == "native":
        delta, extra = _brush(obj, points, ids, s, Path(job)/("sculpt-native-%03d" % serial))
    else:
        raise ValueError("Unknown stroke")
    prior = positions[ids].copy()
    positions[ids] = prior + (weights*delta) @ np.linalg.inv(linear).T
    real = (positions[ids].astype(float) - prior) @ linear.T
    lengths = np.linalg.norm(real, axis=1)
    moved = ids[lengths > 0]
    _require(len(moved) and np.isfinite(real).all(), "No measurable stroke effect")
    if kind in ("move", "normal", "offsets", "taper"):
        _require(np.sum(real * delta) > 0, "Displacement direction was reversed")
    return dict(id=s["id"], op=kind, domain=ids.tolist(), moved=moved.tolist(),
                before_sha256=_coords_sha(prior), after_sha256=_coords_sha(positions[ids]),
                weights_sha256=_coords_sha(weights), maximum_mm=float(lengths.max()),
                accumulated_mm=float(np.linalg.norm((positions[ids].astype(float)-base[ids]) @ linear.T, axis=1).max()),
                **extra)


def _check(obj, before, after, allowed, maximum):
    result = coverage.compare(obj.data, before, after, allowed, obj.matrix_world,
                              mm_per_unit=core.millimeters())
    problems = [k for k in ("flips","degenerate","split_seams","new_intersections","outside") if result[k]]
    if not result["complete"]:
        problems.append("incomplete")
    if result["maximum_mm"] > maximum:
        problems.append("displacement_limit")
    if problems:
        raise ValueError("Unsafe local layer: " + ", ".join(problems) + "; " + str(result.get("incomplete_reasons", [])))
    return result


def apply(obj, before, request, location, layers, job):
    """Create independent layers. Strokes within each layer are ordered; later layers are additive."""
    problems = sorted(set(before["risks"])-{"dependent_objects"})
    _require(not problems and obj.data.users == 1 and not obj.show_only_shape_key,
             "Cannot author on these mesh dependencies: " + ", ".join(problems))
    base = core.coords(obj.data.vertices)
    sk = obj.data.shape_keys
    if sk:
        _require(sk.use_relative and np.array_equal(base, core.coords(sk.reference_key.data)), "Unsupported basis")
    region = location["selection"]
    maximum = request["protect"]["max_mm"]
    additions = dict(added_keys=[], added_properties=[], added_modifiers=[], added_drivers=[])
    records, handoff = [], []
    serial = 0
    original_index = obj.active_shape_key_index
    total = base.copy()
    for layer in layers:
        name = layer["name"]
        now = base.copy()
        entries = []
        for stroke in layer["strokes"]:
            serial += 1
            rec = _one(obj, base, now, request["selection"], region, stroke, job, serial)
            _require(rec["accumulated_mm"] <= maximum, "Stroke exceeds permitted displacement")
            entries.append(rec)
        check = _check(obj, base, now, region["allowed"], maximum)
        _require(check["moved"], "Layer has no net effect")
        ids = np.array(check["moved"], int)
        delta = (now[ids].astype(float)-base[ids])
        if not obj.data.shape_keys:
            obj.shape_key_add(name="Basis", from_mix=False)
        sk = obj.data.shape_keys
        _require(sk.key_blocks.get(name) is None, "Existing shape key or duplicate layer name")
        key = obj.shape_key_add(name=name, from_mix=False)
        _require(key.name == name and key.relative_key == sk.reference_key, "Unexpected key creation")
        key.data.foreach_set("co", now.ravel())
        _require(np.array_equal(core.coords(key.data), now), "Key coordinates differ from the approved layer")
        settings = dict(value=layer.get("strength", 1.), muted=not layer.get("enabled", True))
        transfer = dict(name=name, indices=ids.tolist(), deltas=delta.tolist(), **settings)
        if "guard" in layer:
            spec = layer["guard"]
            # Blender 5.3 can create the new key at full influence. Establish
            # an explicit neutral state before adding the driver.
            key.value = 0.0
            key.mute = False
            rec = pose_guard.attach_key(obj, key, spec)
            for k in additions:
                additions[k].extend(rec[k])
            obj[spec["enabled"]] = bool(layer.get("enabled", True))
            obj[spec["strength"]] = float(settings["value"])
            obj.update_tag()
            transfer["guard"] = spec
        else:
            key.value = settings["value"]
            key.mute = settings["muted"]
            additions["added_keys"].append(name)
        total[ids] += delta
        handoff.append(transfer)
        records.append(dict(name=name, strokes=entries, check=check, stored_sha256=_coords_sha(now)))
    obj.active_shape_key_index = original_index
    obj.data.update()
    bpy.context.view_layer.update()
    full = _check(obj, base, total, region["allowed"], maximum) if len(layers)>1 else records[0]["check"]
    actual = _check(obj, base, core.mix_delta(obj, additions["added_keys"]), region["allowed"], maximum)
    _require(not identity.diff(before, identity.baseline(obj, before, **additions)), "Protected identity changed")
    return dict(additions=additions, layers=records, handoff=handoff, summed_full=full,
                saved_values=actual, evaluation="Original control cage with fixed source triangulation. "
                "Guarded keys at full amount are deliberately checked even when neutral. "
                "Inspect additional active poses and each chosen blend before application.")
