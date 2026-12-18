"""Evaluated surface witnesses bound to the allowed control cage, for independent comparisons."""
from __future__ import annotations
import hashlib
import bpy
import numpy as np
from . import core, coverage, pose_guard


def _hash(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def witness(mesh):
    return dict(topology=pose_guard._topology(mesh),
                uv=[[uv.name, uv.active_render, uv.active_clone,
                     _hash(core.read(uv.data, "uv", 2, np.float32))] for uv in mesh.uv_layers],
                active_uv=mesh.uv_layers.active.name if mesh.uv_layers.active else None,
                material=_hash(core.read(mesh.polygons, "material_index")))


def evaluated(obj):
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data


def baseline(obj, allowed):
    before = evaluated(obj)
    old = core.coords(before.vertices)
    original = witness(before)
    if not np.isfinite(old).all() or len(old) == 0:
        raise ValueError("Empty or invalid evaluated geometry")
    probe_args = np.array(allowed, dtype=np.int32)
    with pose_guard._probe(obj, probe_args) as (proxy, attr):
        ev = evaluated(proxy)
        if not np.array_equal(old, core.coords(ev.vertices)) or original["topology"] != pose_guard._topology(ev):
            raise ValueError("Evaluated probe does not reproduce source")
        propagated = ev.attributes.get(attr)
        if not propagated or propagated.domain != "POINT" or propagated.data_type != "FLOAT":
            raise ValueError("Evaluation loses cage membership")
        field = core.read(propagated.data, "value", dtype=np.float32)
        if not np.isfinite(field).all() or field.min() < -1e-6 or field.max() > 1+1e-6:
            raise ValueError("Mapping produced invalid support")
    support = np.flatnonzero(field >= .999999)
    if not len(support):
        raise ValueError("No evaluated point has complete support in the approved region")
    return dict(positions=old, signature=original, allowed=support.tolist())


def compare(obj, before, maximum_mm, gain=None):
    candidate = evaluated(obj)
    now = witness(candidate)
    problems = [k for k in now if now[k] != before["signature"][k]]
    report = dict(source=before["signature"], actual=now, reasons=problems, allowed=before["allowed"],
                  scope="Evaluated endpoints at the saved frame. Subdivision support is transported on a clone.")
    if "topology" in problems:
        report.update(comparable=False, protection_passed=False)
        return report
    actual = core.coords(candidate.vertices)
    check = coverage.compare(candidate, before["positions"], actual, before["allowed"],
                             obj.matrix_world, mm_per_unit=core.millimeters())
    report.update(coverage=check, comparable=True, actual_position=_hash(actual))
    for key in ("outside", "flips", "degenerate", "split_seams", "new_intersections"):
        if check[key]:
            problems.append(key)
    if not check["complete"]:
        problems.append("incomplete")
    if not check["moved"]:
        problems.append("no_change")
    if check["maximum_mm"] > maximum_mm:
        problems.append("displacement_limit")
    if gain:
        if gain not in obj or type(obj[gain]) not in (int, float, bool):
            raise ValueError("Unknown or non-numeric gate")
        stored = obj[gain]
        try:
            obj[gain] = type(stored)(0)
            obj.update_tag()
            bpy.context.view_layer.update()
            off = evaluated(obj)
            report["restored"] = bool(np.array_equal(core.coords(off.vertices), before["positions"])
                                      and witness(off) == before["signature"])
            if not report["restored"]:
                problems.append("disable_residue")
        finally:
            obj[gain] = stored
            obj.update_tag()
            bpy.context.view_layer.update()
        if not np.array_equal(actual, core.coords(evaluated(obj).vertices)):
            problems.append("re_enable_mismatch")
    report["protection_passed"] = not problems
    return report
