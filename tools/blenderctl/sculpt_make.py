"""Save a job-owned candidate once. Promote it only after a second Blender process agrees."""
import os
from pathlib import Path
import subprocess
import sys

import bpy
from protocol import Failure, atomic_json, digest, read_json
from sculpt_edit_schema import revise
from sculpt_cold import eval_state
from agent_sculpt_workflow_addon import core, identity, strokes, pose_guard


def _check(ok, reason):
    if not ok:
        raise Failure("VALIDATION_FAILED", reason)


def _save(job, obj, before, action, allowed, receipt):
    staging = job/"unverified.blend"
    final = job/"sculpt-candidate.blend"
    _check(not any(os.path.lexists(x) for x in (staging, final)), "Existing job output")
    recorded = dict(pid=os.getpid(), object=obj.name, build=bpy.app.build_hash.decode(), context=core.context(),
                    before=before, action=action, receipt=receipt, allowed=allowed)
    if action != "repair":
        recorded.update(expected=identity.snapshot(obj), eval=eval_state(obj))
        _check(recorded["eval"]["vertices"] > 0, "Empty evaluated mesh")
        keep = identity.diff(before, identity.baseline(obj, before, **receipt["additions"]))
        _check(not keep, "Protected data changed: " + str(keep))
    original_path = bpy.data.filepath
    flags = dict(filepath=str(staging), copy=True, relative_remap=True, check_existing=False, compress=True)
    _check(bpy.ops.wm.save_as_mainfile(**flags) == {"FINISHED"} and staging.is_file() and
           original_path == bpy.data.filepath, "Saving a separate working copy failed")
    recorded["sha256"] = digest(staging)
    atomic_json(job/"sculpt-preflight.json", recorded)
    args = [bpy.app.binary_path, "--background", "--factory-startup", "--disable-autoexec",
            "--offline-mode", "--threads", "1", "--python-exit-code", "23", "--python",
            str(Path(__file__).with_name("sculpt_cold.py")), "--", str(job)]
    with (job/"sculpt-cold.log").open("xb") as stream:
        process = subprocess.run(args, cwd=str(job), stdin=subprocess.DEVNULL, stdout=stream,
                                 stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                                 check=False)
    target = job/"sculpt-cold.json"
    cold = read_json(target) if target.is_file() else {}
    _check(process.returncode == 0 and cold.get("ok") and cold.get("pid") != recorded["pid"] and
           cold.get("sha256") == recorded["sha256"] == digest(staging),
           "Independent Blender verification failed: " + str(cold.get("reason", "see sculpt-cold.log")))
    # The supervisor will promote the pending file after input and code rechecks.
    return dict(candidate=dict(file=str(final), expected_sha256=recorded["sha256"]),
                cold_open=True, cold_report=dict(file=str(target), expected_sha256=digest(target)),
                reviewed=False, applied=False)


def _checked_history(m, loc, actions, field):
    from sculpt_workflow import load
    report = load(m[field])
    required = ("source", "object") if field == "repair_record" else ("source", "object", "snapshot", "location")
    _check(report["version"] == 1 and report["action"] in actions and
           report["build"] == bpy.app.build_hash.decode() and report["context"] == core.context() and
           all(report[k] == m[k] for k in required), "Incompatible " + field)
    prior = report["result"]
    if field == "repair_record":
        _check(prior["candidate"] == m["candidate"] and
               prior["receipt"]["signature"] == report["repair"]["signature"], "Wrong repair candidate or signature")
    else:
        _check(prior["footprint"] == loc["footprint"], "Wrong historical selection")
    cold = load(prior["cold_report"])
    archive = read_json(Path(m[field]["file"]).parent / "sculpt-preflight.json")
    receipt = archive["receipt"]
    entry = prior["receipt"] if field == "repair_record" else {k:prior[k] for k in receipt}
    _check(archive["object"] == m["object"] and archive["action"] == report["action"] and
           archive["context"] == report["context"] and archive["sha256"] == cold["sha256"] and
           archive["pid"] != cold["pid"] and core.digest(receipt) == core.digest(entry) and
           ("receipt_sha256" not in cold or cold["receipt_sha256"] == core.digest(receipt)),
           "History is inconsistent with the exact saved operations")
    _check(prior["cold_open"] is True and cold["ok"] is True and cold["action"] == report["action"] and
           cold["build"] == report["build"] and cold["sha256"] == prior["candidate"]["expected_sha256"],
           "Missing or unrelated cold verification")
    return prior, cold


def _check_saved_layers(obj, before, previous, cold, loc):
    from sculpt_cold import key_probe
    _check(not identity.diff(before, identity.baseline(obj, before, **previous["additions"])) and
           core.digest(identity.snapshot(obj)) == cold["snapshot_sha256"] and
           key_probe(obj, before, previous, loc["selection"]["allowed"]) == cold["layers"],
           "Old version does not reproduce the stored layers")


def _relocalize(obj, request, loc):
    # Cast the old rays through the bare repaired mesh, keeping the recorded camera.
    # Geometry and camera are deliberately bound to two distinct source revisions.
    from sculpt_workflow import resolve
    import numpy as np
    fresh = resolve(obj, request)
    if fresh["footprint"] != loc["footprint"]:
        return None, "repaired_selection_changed"
    if loc["image_hits"]:
        a, b = loc["image_hits"], fresh["image_hits"]
        if a["seeds"] != b["seeds"] or a["rejected"] != b["rejected"] or len(a["hits"]) != len(b["hits"]):
            return None, "image_visibility_changed"
        for i, j in zip(a["hits"], b["hits"]):
            if (any(i[k] != j[k] for k in ("pixel", "vertices", "material")) or
                    not np.allclose(i["world_mm"], j["world_mm"], atol=1e-4, rtol=0)):
                return None, "image_anchor_changed"
    return fresh, None


def migrate(m, request, loc, obj, before, job):
    from agent_sculpt_workflow_addon import migration
    from sculpt_workflow import open_source
    from sculpt_edit_schema import validate_layers
    old, cold = _checked_history(m, loc, ("edit", "redo"), "history")
    patch, _ = _checked_history(m, loc, ("repair",), "repair_record")
    recipes = validate_layers(old["recipe"])
    receipt = patch["receipt"]
    proof = migration.preflight(obj, receipt, old, loc, selection=request["selection"],
                                max_mm=request["protect"]["max_mm"])
    context = core.context()
    open_source(old["candidate"])
    _check(context == core.context(), "History evaluation context changed")
    _check_saved_layers(core.target(m["object"]), before, old, cold, loc)
    open_source(m["candidate"])
    _check(context == core.context(), "Repair evaluation context changed")
    new = core.target(m["object"])
    assessment = migration.assess(new, receipt, proof)
    new_before = identity.snapshot(new)
    updated = None
    if assessment["eligible"]:
        try:
            updated, issue = _relocalize(new, request, loc)
        except (ValueError, Failure) as exc:
            issue = "relocalization_failed: " + str(exc)
        if issue:
            for stroke in assessment["eligible"]:
                stroke["reason"] = issue
            assessment["redo"].extend(assessment["eligible"])
            assessment["eligible"] = []
            for layer in assessment["layers"]:
                layer["redo"] = layer["eligible"] + layer["redo"]
                layer["eligible"] = []
    assessment.update(previous_version=old["candidate"], repaired_version=m["candidate"],
                      unmodified_region_sha256=proof["signature"], replayed=0)
    if not assessment["eligible"]:
        return dict(migration=assessment, pending_redo=len(assessment["redo"]), replayed=0,
                    reviewed=False, applied=False, cold_open=False)
    layers = []
    for layer, plan in zip(recipes, assessment["layers"]):
        count = len(plan["eligible"])
        _check(plan["name"] == layer["name"] and
               plan["eligible"] + plan["redo"] == [s["id"] for s in layer["strokes"]], "Non-prefix replay")
        if count:
            layers.append({**layer, "strokes":layer["strokes"][:count]})
    _check(not identity.diff(new_before, identity.snapshot(new)), "Repair changed while locating")
    transfer = strokes.apply(new, new_before, request, updated, validate_layers(layers), job)
    actual = [(layer["name"], stroke) for layer in transfer["layers"] for stroke in layer["strokes"]]
    _check(len(actual) == len(assessment["eligible"]) and
           all(a["layer"] == name and all(a[k] == b[k] for k in migration._FIELDS)
               for a, (name, b) in zip(assessment["eligible"], actual)), "Migrated stroke evidence changed")
    assessment.update(replayed=len(actual), image_hits=updated["image_hits"],
                      scope="Recomputed on the repaired version and cold-opened. Review contacts and views separately.")
    transfer.update(migration=assessment, recipe=layers)
    saved = _save(job, new, new_before, "migrate", updated["selection"]["allowed"], transfer)
    return dict(**saved, **transfer, footprint=updated["footprint"], pending_redo=len(assessment["redo"]),
                replayed=len(actual))


def _redo(m, loc, before):
    from sculpt_workflow import fresh, open_source
    old, cold = _checked_history(m, loc, ("edit", "redo"), "history")
    ctx = core.context()
    open_source(old["candidate"])
    _check(core.context() == ctx, "History context changed")
    _check_saved_layers(core.target(m["object"]), before, old, cold, loc)
    open_source(m["source"])
    new = core.target(m["object"])
    _check(ctx == core.context() and fresh(m, ctx, new) == before, "Source changed during replay")
    return revise(old["recipe"], m["revision"]), old, new


def _prefix(previous, receipt, revision):
    name, mark = revision["layer"], revision["stroke"]
    old = next(entry for entry in previous["layers"] if entry["name"] == name)
    now = next(entry for entry in receipt["layers"] if entry["name"] == name)
    index = next(i for i, s in enumerate(old["strokes"]) if s["id"] == mark)
    if revision["operation"] == "insert_after":
        index += 1
    keys = ("id", "before_sha256", "after_sha256", "weights_sha256", "moved", "domain")
    for field in ("handoff", "layers"):
        def unrelated(doc):
            return [item for item in doc[field] if item["name"] != name]
        if field == "handoff":
            _check(unrelated(previous) == unrelated(receipt), "Independent layer or settings changed")
        else:
            def checkpoints(doc):
                return [(item["name"], item["stored_sha256"],
                         [[s[k] for k in keys] for s in item["strokes"]]) for item in unrelated(doc)]
            _check(checkpoints(previous) == checkpoints(receipt), "Independent stroke history changed")
    _check(all(a[k] == b[k] for a,b in zip(old["strokes"][:index], now["strokes"][:index])
               for k in keys), "Stroke prefix changed, explicit rebase required")
    return dict(layer=name, original=mark, operation=revision["operation"], matched_prefix=index,
                recomputed=[s["id"] for s in now["strokes"][index:]],
                independent_layers=[k["name"] for k in receipt["layers"] if k["name"] != name])


def produce(action, m, request, loc, obj, before, job):
    allowed = loc["selection"]["allowed"]
    if action == "migrate":
        return migrate(m, request, loc, obj, before, job)
    if action.startswith("repair"):
        from agent_sculpt_workflow_addon import repair
        if action == "repair-plan":
            return repair.plan(obj, m["repair"], allowed)
        receipt = repair.apply(obj, m["repair"], allowed)
    elif action.startswith("pose"):
        spec = m["pose"]
        _check(spec["direction"]["distance_mm"] <= request["protect"]["max_mm"], "Displacement limit")
        if action == "pose-plan":
            return pose_guard.recipe(obj, spec, allowed)
        result = pose_guard.apply(obj, spec, allowed)
        receipt = dict(additions={k:v for k,v in result.items() if k.startswith("added_")},
                       handoff=[dict(name=spec["layer"], guard=spec, proof=result["guard"], allowed=allowed)])
    else:
        layers, old, obj = (m["layers"], None, obj) if action == "edit" else _redo(m, loc, before)
        receipt = strokes.apply(obj, before, request, loc, layers, job)
        receipt["recipe"] = layers
        if old:
            receipt["replay"] = _prefix(old, receipt, m["revision"])
    release = _save(job, obj, before, action, allowed, receipt)
    return dict(**release, footprint=loc["footprint"], receipt=receipt) if action == "repair" else dict(
        **release, **receipt, footprint=loc["footprint"])
