"""Bounded visibility witnesses for a board mark. No modelling or shape assessment."""
from collections import Counter
import math

import bpy
import numpy as np

from . import core, projection


def _samples(mark, error, spacing):
    """Yield receiver samples and separate guards. Never grow a selection with halo pixels."""
    if "point" in mark:
        x, y = mark["point"]
        yield "point", [x, y], True
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            yield "uncertainty", [x + error*dx, y + error*dy], False
        return

    vertices = np.array(mark["polygon"], dtype=float)
    end = np.roll(vertices, -1, axis=0)
    lo, hi = vertices.min(0), vertices.max(0)
    if abs(np.sum(vertices[:, 0]*end[:, 1] - vertices[:, 1]*end[:, 0])) < 1:
        raise ValueError("Empty or degenerate lasso")
    for a, b in zip(vertices, end):
        delta = b-a
        size = np.linalg.norm(delta)
        if size == 0:
            continue
        normal = np.array([-delta[1], delta[0]]) / size * error
        count = math.ceil(size)
        for i in range(count):
            p = a + delta * (i/count)
            yield "edge", p.tolist(), True
            for side in (-1, 1):
                yield "edge_guard", (p + normal*side).tolist(), False

    # Compare the old centre grid with a staggered grid. Finish with a full
    # integer raster, or explicitly leave the result incomplete at the budget.
    for role, step, shift in (("centres", spacing, .5), ("offset", spacing, 0.), ("raster", 1, 0.)):
        for y in np.arange(lo[1]+shift*step, hi[1], step):
            cross = (vertices[:, 1] > y) != (end[:, 1] > y)
            a, b = vertices[cross], end[cross]
            cuts = np.sort(a[:, 0]+(y-a[:, 1])*(b[:, 0]-a[:, 0])/(b[:, 1]-a[:, 1]))
            for x in np.arange(lo[0]+shift*step, hi[0], step):
                if np.searchsorted(cuts, x) % 2:
                    yield role, [float(x), float(y)], True


def _layers(view, pixel, graph, mm):
    origin, direction, distance = view.ray(pixel)
    layers = []
    for _ in range(4):
        hit, pos, _, face, obj, matrix = bpy.context.scene.ray_cast(graph, origin, direction, distance=distance)
        if not hit:
            break
        layers.append(dict(object=obj.name, ray_face=face, world_mm=(np.asarray(pos)*mm).tolist(),
                           direct_mesh=obj.type == "MESH" and
                           bool(np.allclose(matrix, obj.matrix_world, rtol=0, atol=1e-7))))
        # Behind samples are advisory, never alternate targets. Avoid self hits.
        advance = (pos-origin).length + .02/mm
        if advance >= distance:
            break
        distance -= advance
        origin += direction*advance
    return layers


def sample(view, mark, error, budget, spacing):
    graph = bpy.context.evaluated_depsgraph_get()
    mm = core.millimeters()
    rows, reasons, seen, targets = [], [], {}, {}
    counts, objects = Counter(), Counter()
    for role, pixel, select in _samples(mark, error, spacing):
        key = tuple(round(v, 6) for v in pixel)
        if key not in seen:
            if len(rows) == budget:
                reasons.append("budget_exhausted")
                break
            try:
                layers = _layers(view, pixel, graph, mm)
            except ValueError:
                reasons.append("outside_tile")
                break
            row = dict(pixel=pixel, roles=[], layers=layers)
            seen[key] = row
            rows.append(row)
            if len(layers) > 1:
                row["same_object_behind"] = any(z["object"] == layers[0]["object"] for z in layers[1:])
            if layers:
                front = layers[0]
                objects[front["object"]] += 1
                if not front["direct_mesh"]:
                    reasons.append("unverified_instance")
            else:
                reasons.append("miss")
        row = seen[key]
        row["roles"].append(role)
        counts[role] += 1
        if select:
            targets[key] = pixel
    if len(objects) > 1:
        reasons.append("multiple_front_objects")
    # Neighbouring hits discontinuous in depth can be different parts of the
    # same object. A steep tangent is also ambiguous. Require another view.
    for (x, y), row in seen.items():
        if not row["layers"]:
            continue
        for dx, dy in ((1, 0), (0, 1), (error, 0), (0, error)):
            other = seen.get((round(x+dx, 6), round(y+dy, 6)))
            if not other or not other["layers"]:
                continue
            p, q = (np.array(r["layers"][0]["world_mm"]) for r in (row, other))
            # Compare world separation with the tangent-plane pixel footprint.
            clip = view.clip @ np.r_[p/mm, 1.]
            h = clip/clip[3]
            h[0] += 2*(view.n-1)/((view.w-1)*view.width)
            local = view.inv @ h
            pixel_mm = np.linalg.norm(local[:3]/local[3]*mm-p)
            if np.linalg.norm(p-q) > 5*pixel_mm*(dx+dy) + .02:
                reasons.append("front_depth_break")
                row["depth_break_to"] = other["pixel"]
                break
    return dict(witnesses=rows, counts=dict(counts), candidate_objects=dict(objects),
                budget=budget, spacing_px=spacing, complete=not ({"budget_exhausted","outside_tile"} & set(reasons)),
                reasons=sorted(set(reasons)), limitation="Sampled first hits only. Subpixel or coincident layers "
                "cannot be excluded. Up to 3 further intersections, 0.02 mm advance, never selected."), list(targets.values())


def blockers(tile):
    """Exclude display modes that scene.ray_cast cannot certify as opaque first hits."""
    result = []
    for obj in bpy.context.view_layer.objects:
        if not obj.visible_get() or obj.type in {"CAMERA", "LIGHT", "ARMATURE", "SPEAKER"}:
            continue
        # In the preview worker a plain solid tile disables overlays, including
        # reference-image empties. This says nothing about wire-overlay tiles.
        if (obj.type == "EMPTY" and not obj.is_instancer and
                (obj.empty_display_type != "IMAGE" or
                 (tile["mode"] == "solid" and "wire_overlay" not in tile))):
            continue
        if (obj.type != "MESH" or obj.is_instancer or obj.show_in_front or
                obj.display_type in {"WIRE", "BOUNDS"} or obj.library or obj.override_library):
            result.append(obj.name)
    if any(item.is_instance for item in bpy.context.evaluated_depsgraph_get().object_instances):
        result.append("evaluated_instances")
    return result


def trace(obj, source, view, report, points):
    """Re-run the original source-lineage implementation. No raw evaluated face IDs escape as selectors."""
    if len(points) > 1024:
        raise ValueError("Over 1024 candidate pixels. Narrow the region.")
    return projection.pick(obj, source, {"view": view, "points": points}, report)
