"""Validate predictions before any mutation. Rebuild from the signed neutral source on replay/undo."""
import hashlib
import os
from pathlib import Path
import subprocess
import numpy as np
import bpy

from protocol import atomic_json, digest, read_json
from sculpt_cold import eval_state
from agent_sculpt_workflow_addon import core, coverage, surface
from . import adapter, symmetry
from .mesh import require
from .solver import layer_crossing, solve


def _sha(points):
    return hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest()


def _save(job, obj, expected, evaluated, code):
    staging, final = job / "unverified.blend", job / "batch-candidate.blend"
    require(not any(os.path.lexists(p) for p in (staging, final)), "Existing candidate")
    context = core.context()
    path = bpy.data.filepath
    flags = dict(filepath=str(staging), copy=True, relative_remap=True, check_existing=False, compress=True)
    require(bpy.ops.wm.save_as_mainfile(**flags) == {"FINISHED"} and staging.is_file() and
            bpy.data.filepath == path, "Could not save separate candidate")
    sha = digest(staging)
    atomic_json(job / "batch-preflight.json", dict(
        pid=os.getpid(), object=obj.name, build=bpy.app.build_hash.decode(), sha256=sha, context=context,
        implementation_sha256=code, expected=expected, evaluated=evaluated,
        edit_mirror_x=bool(obj.data.use_mirror_x)))
    command = [bpy.app.binary_path, "--background", "--factory-startup", "--disable-autoexec",
               "--offline-mode", "--threads", "1", "--python-exit-code", "23", "--python",
               str(Path(__file__).with_name("cold.py")), "--", str(job)]
    with (job / "batch-cold.log").open("xb") as log:
        run = subprocess.run(command, cwd=str(job), stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                             check=False, timeout=300)
    path = job / "batch-cold.json"
    cold = read_json(path) if path.is_file() else {}
    require(run.returncode == 0 and cold.get("ok") is True and cold.get("pid") != os.getpid() and
            cold["sha256"] == sha == digest(staging) and cold["identity_sha256"] == core.digest(expected)
            and cold["control_sha256"] == expected["hashes"]["position"],
            "Independent Blender verification failed: " + str(cold.get("reason", "see batch-cold.log")))
    return dict(cold_open=True, cold_report=dict(file=str(path), expected_sha256=digest(path)),
                candidate=dict(file=str(final), expected_sha256=sha))


def _prediction(c, original, source, recipe, code, omit=()):
    proposed, domain, plan = solve(c, recipe, omit=omit)
    points, actual = adapter.quantize(c, original, proposed)
    canonical = dict(recipe, controls=sorted(recipe["controls"], key=lambda item: item["id"]))
    signature = core.digest(dict(version=1, source=source, recipe=canonical, implementation=code,
                                 omit=sorted(omit), geometry=_sha(points), original=_sha(original)))
    return signature, points, actual, proposed, domain, plan


def _assessment(obj, c, baseline, prediction, recipe, restore):
    signature, points, actual, proposed, domain, plan = prediction
    if plan["symmetry_x"]:
        plan["mirror_check"] = symmetry.validate(c, actual)
    # Existing exact-pair machinery checks all incident triangles against the entire mesh.
    check = coverage.compare(obj.data, baseline, points, plan["allowed"], obj.matrix_world,
                             mm_per_unit=core.millimeters())
    moved = np.asarray(check["moved"], int)
    for i, trace in plan["trace"].items():
        trace["actual_mm"] = actual[int(i)].tolist()
    touched = c.mark(moved)[c.e].any(axis=1)
    edge = c.e[touched]
    initial = c.lengths[touched]
    current = np.linalg.norm((c.p[edge[:, 1]] + actual[edge[:, 1]]) -
                             (c.p[edge[:, 0]] + actual[edge[:, 0]]), axis=1)
    require(np.all(initial > 1e-12), "Collapsed incident edge in source")
    ratio = current / initial
    growth, shrink = float(ratio.max(initial=1.)), float(ratio.min(initial=1.))
    stretch = recipe.get("max_stretch", 1.5)
    forbidden = np.linalg.norm(actual[~domain], axis=1)
    follow = np.asarray(plan["follow_core"], int)
    error = float(np.linalg.norm((actual - proposed)[follow], axis=1).max(initial=0))
    reasons = [k for k in ("outside", "flips", "degenerate", "new_intersections", "split_seams") if check[k]]
    if not check["complete"]:
        reasons.append("incomplete_geometry_check")
    if not len(moved) and not restore:
        reasons.append("no_effect")
    elif len(moved) and not check["affected_triangles"]:
        # Loose vertices affect a raw position digest, never the control surface.
        reasons.append("no_surface_effect")
    if check["maximum_mm"] > recipe["max_mm"]:
        reasons.append("displacement_limit")
    if growth > stretch or shrink * stretch < 1:
        reasons.append("edge_length_limit")
    if error > .001:
        reasons.append("follow_quantization_above_one_micron")
    if restore and not np.array_equal(points, baseline):
        reasons.append("restore_failed")
    if not reasons and not restore:
        triangles = core.read(obj.data.loop_triangles, "vertices", 3)
        crossing = layer_crossing(c, triangles, actual)
        check["layer_guard"] = dict(scope="Detached control islands, linear vertex/face side changes",
                                    crossing=crossing)
        if crossing:
            reasons.append("detached_layer_crossing")
    summary = dict(allowed=len(plan["allowed"]), covered=len(plan["covered"]), moved=len(moved),
                   fixed_max_mm=float(forbidden.max(initial=0.)), max_mm=check["maximum_mm"],
                   overlap=len(plan["overlap"]), conflicts_split=len(plan["split"]),
                   rigid=len(follow), rigid_error_mm=error, min_edge_ratio=shrink, max_edge_ratio=growth,
                   old_intersections=check["old_intersections"], new_intersections=check["new_intersections"],
                   flips=check["flips"], incomplete=check["incomplete_reasons"])
    # Triangle indices alone are of little use for refining a selection: include
    # their control loops and material slots so an agent can identify both sheets.
    pairs = check["new_pairs"] + check["old_pairs"] + check["removed_pairs"]
    tri_ids = set(check["flip_sample"] + check["degenerate_sample"])
    if check.get("layer_guard", {}).get("crossing"):
        tri_ids.add(check["layer_guard"]["crossing"]["support_triangle"])
    tri_ids.update(i for pair in pairs for i in pair)
    details = []
    for i in sorted(tri_ids):
        tri = obj.data.loop_triangles[i]
        details.append(dict(index=i, polygon=tri.polygon_index, vertices=list(tri.vertices),
                            material=obj.data.polygons[tri.polygon_index].material_index))
    return dict(summary=summary, plan=plan, coverage=check, triangle_samples=details,
                delta_mm=actual[moved].tolist(),
                delta_order="coverage.moved", ready=not reasons, reasons=reasons,
                original_sha256=_sha(baseline), geometry_sha256=_sha(points),
                **({"signature": signature} if not reasons else {}))


def edit(m, job, code, obj, snapshot, cage, key):
    mode, initial = m["mode"], core.coords(obj.data.vertices)
    old = None
    if mode in ("undo", "replay"):
        link = m["history"]
        old = read_json(link["file"], expected_sha256=link["expected_sha256"])
        require(old["source"] == m["source"] and old["object"] == obj.name and old["mode"] == "apply"
                and old["implementation_sha256"] == code, "History no longer matches")
        recipe = old["recipe"]
    else:
        recipe = m["recipe"]
    require(recipe["target"] == key, "Stale region binding: query the exact current source and object")
    pred = _prediction(cage, initial, m["source"], recipe, code)
    if old:
        result = old["result"]
        require(pred[0] == old["signature"] == result["signature"] and
                result["geometry_sha256"] == _sha(pred[1]) and result["original_sha256"] == _sha(initial),
                "Historical prediction does not reproduce the accepted result")
    if mode == "apply":
        require(pred[0] == m["signature"], "Preview signature mismatch: check source, recipe and implementation")
    restore = False
    if mode == "undo":
        names = [control["id"] for control in recipe["controls"]]
        omit = m.get("omit", names)
        restore = set(omit) == set(names)
        pred = _prediction(cage, initial, m["source"], recipe, code, omit=omit)
        if not restore:
            require(_sha(pred[1]) != old["result"]["geometry_sha256"], "Omission had no effect")
    info = _assessment(obj, cage, initial, pred, recipe, restore)
    if mode == "preview":
        return info
    require(info["ready"], "Unsafe candidate: " + str(info["reasons"]))
    pre = eval_state(obj)
    require(pre["vertices"] > 0, "Empty evaluated surface")
    expected = snapshot["identity"] if restore else adapter.set_positions(obj, pred[1], snapshot["identity"])
    if not restore:
        require(obj.data.use_mirror_x, "Edit X mirror not enabled")
    post = eval_state(obj)
    require(post["witness"] == pre["witness"], "Changed evaluated topology, material or UV")
    require((post["position"] == pre["position"]) == restore,
            "Expected the evaluated geometry to reflect the actual change")
    require(expected["hashes"]["position"] == info["geometry_sha256"], "Unexpected stored position hash")
    if old and mode == "replay":
        require(post == old["result"]["evaluated_after"], "Replay surface differs from accepted result")
    info.update(evaluated_before=pre, evaluated_after=post, restored=restore, replayed=mode == "replay")
    info.update(_save(job, obj, expected, post, code))
    return info
