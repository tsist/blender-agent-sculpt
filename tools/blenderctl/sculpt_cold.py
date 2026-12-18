"""Isolated child of the public sculpt worker. Read only. No user Python is executed."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import ROOT, atomic_json, read_json, digest
sys.path.insert(0, str(ROOT / "tools"))

import bpy
import numpy as np
from agent_sculpt_workflow_addon import core, identity, pose_guard, surface


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def positions(mesh):
    return core.coords(mesh.vertices)


def eval_state(obj):
    m = surface.evaluated(obj)
    return dict(vertices=len(m.vertices), topology=pose_guard._topology(m),
                position=surface._hash(positions(m)), witness=surface.witness(m))


def key_probe(obj, before, evidence, allowed):
    layers = evidence["handoff"]
    keys = obj.data.shape_keys
    base = positions(obj.data)
    require(np.array_equal(base, core.coords(keys.reference_key.data)), "Reference key changed")
    checked = []
    for recipe in layers:
        k = keys.key_blocks[recipe["name"]]
        ids = np.array(recipe["indices"])
        actual = core.coords(k.data)
        changed = np.flatnonzero((actual != base).any(axis=1))
        require(np.array_equal(ids, changed) and np.isin(ids, allowed).all(), "Layer footprint changed")
        require(np.array_equal(base[ids].astype(float)+recipe["deltas"], actual[ids]),
                "Layer displacement changed")
        checked.append(dict(name=k.name, changed=len(ids), amount=k.value, muted=k.mute))
    return checked


def pose_probe(obj, recipe):
    config = recipe["guard"]
    proof = recipe["proof"]
    probe = obj.modifiers[config["layer"]]
    old = obj.modifiers[config["subdivision"]]
    rig = bpy.data.objects[config["armature"]]
    controls = [(rig.pose.bones[c["bone"]], "XYZ".index(c["axis"]), c["scale"]) for c in config["controls"]]
    starting = [(b, b.location.copy()) for b, _, _ in controls]
    enabled, strength = config["enabled"], config["strength"]
    init = [obj[enabled], obj[strength], old.levels]
    rows = []
    try:
        for level in proof["levels"]:
            old.levels = level["level"]
            for i, state in enumerate(level["states"]):
                pose_guard._pose(controls, len(controls), float(i))
                measurements = []
                for active, amount in ((False, 1.), (True, 0.), (True, .5), (True, 1.), (False, 1.)):
                    obj[enabled], obj[strength] = active, amount
                    obj.update_tag()
                    bpy.context.view_layer.update()
                    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                    require(not list(ev.modifiers[probe.name].node_warnings), "Geometry node warnings")
                    a = positions(ev.data)
                    require(pose_guard._topology(ev.data) == level["topology"], "Unexpected evaluated topology")
                    if not active or amount == 0 or not i:
                        require(surface._hash(a) == state["position"], "Disabled or neutral residue")
                        original = a
                    delta = a.astype(float)-original
                    moved = np.flatnonzero(np.any(a != original, axis=1))
                    mm = np.linalg.norm(delta, axis=1)*proof["mm_per_local"]
                    if active and i and amount:
                        require(set(moved.tolist()) == set(level["indices"]), "Unexpected active footprint")
                        desired = amount*config["direction"]["distance_mm"]
                        require(np.max(np.abs(mm[moved]-desired)) < max(1e-4, desired*.001),
                                "Unexpected pose displacement")
                    measurements.append(dict(enabled=active, amount=amount, moved=moved.tolist(),
                                             maximum_mm=float(mm.max())))
                rows.append(dict(level=level["level"], pose=i, measurements=measurements))
    finally:
        for bone, v in starting:
            bone.location = v
        obj[enabled], obj[strength], old.levels = init
        obj.update_tag()
        bpy.context.view_layer.update()
    return rows


def verify(job):
    import os
    data = read_json(job / "sculpt-preflight.json")
    pending = job / "unverified.blend"
    require(bpy.app.background and bpy.app.build_hash.decode() == data["build"] and
            digest(pending) == data["sha256"] and os.getpid() != data["pid"], "Cold open binding mismatch")
    require(bpy.ops.wm.open_mainfile(filepath=str(pending), load_ui=False, use_scripts=False) == {"FINISHED"},
            "Cannot reopen")
    bpy.context.view_layer.update()
    require(core.context() == data["context"], "Reopened context differs")
    obj = core.target(data["object"])
    receipt = data["receipt"]
    result = dict(pid=os.getpid(), build=data["build"], sha256=data["sha256"], action=data["action"],
                  receipt_sha256=core.digest(receipt))
    if data["action"] == "repair":
        from agent_sculpt_workflow_addon import repair
        result["repair"] = repair.verify(obj, receipt)
    else:
        before = data["before"]
        projected = identity.baseline(obj, before, **receipt["additions"])
        changes = identity.diff(before, projected)
        require(not changes, "Stored protection changed on reopening: " + str(changes))
        now = identity.snapshot(obj)
        require(not identity.diff(data["expected"], now), "Layer or dependency changed on reopening: " +
                str(identity.diff(data["expected"], now)))
        result["snapshot_sha256"] = core.digest(now)
        if data["action"] == "pose":
            result["pose"] = pose_probe(obj, receipt["handoff"][0])
        else:
            result["layers"] = key_probe(obj, before, receipt, data["allowed"])
        require(data["eval"] == eval_state(obj), "Cold evaluated state changed")
    require(digest(pending) == data["sha256"], "Candidate changed during cold open")
    result["ok"] = True
    return result


if __name__ == "__main__":
    import traceback
    folder = Path(sys.argv[sys.argv.index("--")+1])
    try:
        atomic_json(folder/"sculpt-cold.json", verify(folder))
    except Exception as e:
        atomic_json(folder/"sculpt-cold.json", dict(ok=False, reason=str(e)))
        traceback.print_exc()
        raise
