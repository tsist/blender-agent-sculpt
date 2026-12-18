"""Blender background checks. No authority to apply, undo, or otherwise drive the live scene."""
from copy import deepcopy
from pathlib import Path
import os
import time
import uuid

import bpy
import numpy as np
from protocol import ROOT, atomic_json, read_json, digest
from filesystem import FileGuard
from sculpt_workflow import (require, open_source, load, follow_differences, delta_report, fresh)
from sculpt_make import _checked_history, _check_saved_layers
from sculpt_cold import pose_probe, eval_state
from sculpt_contract import implementation, MAX_BLEND
from sculpt_edit_schema import validate_layers
from sculpt_pose_schema import normalize as validate_guard
from agent_sculpt_workflow_addon import core, identity, contacts, handoff, live_files as live, pose_guard, surface


def capture(m, job):
    """Consume one short-lived explicit panel request. Only the GUI saves its own copy."""
    live.check_host()
    session = m["session"]
    path = Path(session["file"])
    folder = live.path_for(path.parent)
    require(ROOT == live.ROOT and path.name == "session.json" and path.resolve() == path,
            "Expected the private panel session file")
    ticket = load(session)
    live.valid(folder, ticket)
    require(ticket["gui_pid"] != os.getpid(), "Capture must be independently reopened")
    claim = dict(session=session, nonce=uuid.uuid4().hex, pid=os.getpid())
    source = folder/"source.blend"
    require(not any(os.path.lexists(folder/k) for k in ("source.blend","response.json","claim.json")),
            "This capture is already consumed")
    live.publish(folder/"claim.json", claim)
    response = folder/"response.json"
    begin = time.monotonic()
    while not response.is_file():
        live.valid(folder, ticket)
        require(time.monotonic()-begin < 150, "Panel disconnected or timed out")
        time.sleep(.15)
    ack = live.read(response, 65536)
    require(ack.get("claim") == claim and ack.get("ok") is True,
            "Snapshot not issued: " + str(ack.get("error", "invalid claim")))
    live.valid(folder, ticket)
    require(source.is_file() and not source.is_symlink() and source.resolve() == source and
            0 < source.stat().st_size <= MAX_BLEND and ack["source"]["file"] == str(source),
            "Expected a new copy in the session directory")
    with FileGuard(source) as guard:
        desc = ack["source"]
        require(guard.sha256() == desc["expected_sha256"], "Unstable capture")
        open_source(desc)
        obj = core.target(ticket["source"]["object"])
        handoff._safe(obj)
        target = core.snapshot(obj)
        require(live.source_state(obj, target["identity"]) == ticket["source"] and
                guard.sha256() == desc["expected_sha256"], "Reopened file differs from the live source")
        live.valid(folder, ticket)
        snap = job/"sculpt-snapshot.json"
        atomic_json(snap, dict(version=1, action="snapshot", context=core.context(), source=desc, object=obj.name,
            target=target, blender=bpy.app.version_string, build=live.BUILD, implementation_sha256=implementation(),
            capture_id=folder.name, seconds=time.monotonic()-begin))
    return dict(version=1, action="capture", session=session, source=desc, object=obj.name, context=core.context(),
                target=target, result=dict(capture_snapshot=live.descriptor(snap), session_id=folder.name,
                    gui_pid=ticket["gui_pid"], reopen_pid=os.getpid(), source_state=ticket["source"],
                    dirty=ticket["dirty"], saved=ticket["saved"], applied=False, cold_open=True))


def _bind_guard(obj, spec, row, test, settings):
    """Do not let a changed sample schedule silently turn off the contact gate."""
    validate_guard(spec)
    require(test is not None and test.get("armature") == spec["armature"] and
            test.get("subdivision") == dict(modifier=spec["subdivision"], levels=[e["level"] for e in spec["levels"]]),
            "A guarded layer needs the calibrated armature and all its subdivision levels")
    sw = test.get("switch", {})
    require(sw.get("enabled") == spec["enabled"] and sw.get("strength") == spec["strength"] and
            sw.get("probe") == row.get("proof", {}).get("probe"), "Wrong active switch or probe")
    sw["amount"] = settings[row["name"]]["strength"]
    names = []
    for x in spec["controls"]:
        matching = [k for k, item in test["controls"].items()
                    if all(item[v] == x[v] for v in ("axis","bone","scale"))]
        require(len(matching) == 1, "Scheduled control differs from the calibrated driver")
        names.extend(matching)
    regular = [s for s in test["samples"] if not s.get("pressure")]
    primary = test["pairs"][0]
    require(all(primary in s.get("requires_clear", []) for s in regular) and
            test.get("movable", primary[0]) == primary[0], "Require primary contact clearance in every regular pose")
    amounts = []
    for s in regular:
        values = s["values"]
        if any(v != 0 for k,v in values.items() if k not in names):
            continue
        factors = {values.get(k,0.) for k in names}
        if len(factors) == 1:
            amounts.extend(factors)
    require(0 in amounts and 1 in amounts and any(0 < f < 1 and
            f*sum(c["weight"] for c in spec["controls"]) > spec["threshold"] for f in amounts),
            "Include neutral, active intermediate and full multi-control poses")
    require(obj.modifiers.get(spec["subdivision"]) is not None, "Missing calibrated subdivision")


def _check_receipt(m, loc, obj, before):
    prior, cold = _checked_history(m, loc, ("edit","redo","pose"), "history")
    require(prior["candidate"] == m["candidate"], "Handoff is for a different candidate")
    rows = prior["handoff"]
    allowed = loc["selection"]["allowed"]
    handoff._safe(obj)
    handoff._validate(obj, before, rows)
    if cold["action"] == "pose":
        require(len(rows)==1 and rows[0]["allowed"] == allowed, "Wrong evaluated allowance")
        spec = validate_guard(rows[0]["guard"])
        require(spec == load(m["history"])["pose"], "The pose recipe changed")
        fresh_proof = pose_guard.recipe(obj, spec, allowed)
        require(all(rows[0]["proof"][k] == v for k,v in fresh_proof.items()), "Stale control mapping")
    else:
        recipe = validate_layers(prior["recipe"])
        require(len(recipe) == len(rows) and all(
            r["name"] == x["name"] and r["value"] == x.get("strength",1.) and
            r["muted"] == (not x.get("enabled",True)) and r.get("guard") == x.get("guard")
            for r,x in zip(rows,recipe)), "Layer recipe changed")
    require(not follow_differences(loc), "Source follow dependency changed")
    ctx = core.context()
    open_source(m["candidate"])
    candidate = core.target(m["object"])
    require(core.context() == ctx and not follow_differences(loc), "Candidate context or protected follower changed")
    if cold["action"] == "pose":
        require(not identity.diff(before, identity.baseline(candidate, before, **prior["additions"])) and
                core.digest(identity.snapshot(candidate)) == cold["snapshot_sha256"] and
                pose_probe(candidate, rows[0]) == cold["pose"], "Pose layer differs on independent replay")
    else:
        _check_saved_layers(candidate, before, prior, cold, loc)
    expected = eval_state(candidate)
    open_source(m["source"])
    obj = core.target(m["object"])
    require(core.context() == ctx and fresh(m, ctx, obj) == before, "Source changed before replay")
    return obj, prior, cold, expected


def _set_values(obj, rows, settings):
    for row in rows:
        name = row["name"]
        value = settings[name]
        if "guard" in row:
            g = row["guard"]
            obj[g["enabled"]] = value["enabled"]
            obj[g["strength"]] = value["strength"]
            obj.update_tag()
        else:
            key = obj.data.shape_keys.key_blocks[name]
            key.value, key.mute = value["strength"], not value["enabled"]
    bpy.context.view_layer.update()


def _guard_surface(obj, row, before, maximum):
    """Check the actual trigger at both densities, against untouched source endpoints."""
    spec = row["guard"]
    rig = bpy.data.objects[spec["armature"]]
    controls = [(rig.pose.bones[c["bone"]],"XYZ".index(c["axis"]), c["scale"]) for c in spec["controls"]]
    sub = obj.modifiers[spec["subdivision"]]
    initial = [(bone,bone.location.copy()) for bone,_,_ in controls]
    level = sub.levels
    output = []
    try:
        for r in row["proof"]["levels"]:
            sub.levels = r["level"]
            pose_guard._pose(controls, len(controls), 1.)
            expected = before[r["level"]]
            rec = surface.compare(obj, expected, maximum, spec["enabled"])
            cov = rec.get("coverage", {})
            if sorted(cov.get("moved", [])) != sorted(r["indices"]):
                rec["reasons"].append("wrong_trigger_footprint")
            output.append(dict(level=r["level"], reasons=rec["reasons"], moved=cov.get("moved", []),
                               maximum_mm=cov.get("maximum_mm"), complete=cov.get("complete",False),
                               restored=rec.get("restored",False), coverage=cov))
    finally:
        for b,v in initial:
            b.location = v
        sub.levels = level
        bpy.context.view_layer.update()
    return output


def _original_surfaces(obj, row):
    spec = row["guard"]
    rig = bpy.data.objects[spec["armature"]]
    controls = [(rig.pose.bones[c["bone"]],"XYZ".index(c["axis"]),c["scale"]) for c in spec["controls"]]
    sub = obj.modifiers[spec["subdivision"]]
    initial = [(bone,bone.location.copy()) for bone,_,_ in controls]
    old = sub.levels
    witnesses = {}
    try:
        for r in row["proof"]["levels"]:
            sub.levels = r["level"]
            pose_guard._pose(controls, len(controls), 1.)
            w = surface.baseline(obj, row["allowed"])
            require(surface._hash(w["positions"]) == r["states"][1]["position"], "Changed trigger pose")
            witnesses[r["level"]] = w
    finally:
        for b,v in initial:
            b.location = v
        sub.levels = old
        bpy.context.view_layer.update()
    return witnesses


def _sample_isolated(obj, test, branch, enabled=True):
    # Bringing an excluded parented object into evaluation may refresh its
    # cached matrix_world even when no authored channel changes. Keep that
    # process state out of the handoff and check the local controls separately.
    rig = bpy.data.objects[test["armature"]]
    def authored():
        return core.digest([[[o.name, list(map(list,o.matrix_basis)), o.hide_viewport, o.hide_get(),
                             [(mod.name,mod.show_viewport) for mod in o.modifiers]]
                            for o in [obj,rig,*[bpy.data.objects[n] for n in test.get("helpers",[])]]],
                            [[b.name,list(map(list,b.matrix_basis))] for b in rig.pose.bones],
                            identity._custom(obj),identity._keys(obj.data.shape_keys)])
    start = authored()
    results = contacts.sample(test, branch=branch, active_enabled=enabled)
    require(start == authored(), "Pose sampling altered stored local controls or helper settings")
    return results


def verify(m, request, loc, obj, before, job):
    """Rebuild only certified local additions. The CLI never applies to the open project."""
    obj, prior, cold, expected = _check_receipt(m, loc, obj, before)
    rows = prior["handoff"]
    test = deepcopy(m.get("test"))
    settings = handoff._settings(rows, m.get("settings"))
    require(set(settings) == {r["name"] for r in rows}, "Every layer needs a strength and explicit switch")
    ticket = m.get("ticket")
    binding = dict(source_sha256=core.digest(before), selection_sha256=m["location"]["expected_sha256"],
                   candidate_sha256=m["candidate"]["expected_sha256"], layers_sha256=core.digest(rows),
                   settings=settings)
    if ticket:
        require(all(ticket[k] == v for k,v in binding.items()) and
                ticket["digest"] == core.digest({k:v for k,v in ticket.items() if k != "digest"}),
                "Changed candidate, settings, scope or ticket")
    guards = [row for row in rows if "guard" in row]
    enabled = True
    if guards:
        require(len(guards) == 1 and len(rows) == 1, "Check each triggered correction independently")
        _bind_guard(obj, guards[0]["guard"], guards[0], test, settings)
        enabled = settings[guards[0]["name"]]["enabled"]
    elif test:
        require("switch" not in test, "Ordinary layers cannot change an unrelated switch")
    if any(mod.type == "ARMATURE" for mod in obj.modifiers):
        require(test and any(mod.type == "ARMATURE" and mod.object and mod.object.name == test["armature"]
                             for mod in obj.modifiers), "A rigged target requires its own pose and contact schedule")
        require(set(before["dependents"]) <= set(test.get("helpers", [])),
                "Include all dependent meshes in the protected helper list")
    origin = live.source_state(obj, before)
    output = dict(preview_ready=True, passed=False, reasons=[], applied=False, reviewed=False, binding=binding,
                  handoff=rows, before=before, source_state=origin, request_sha256=core.digest(request),
                  follow=loc["follow"], protected_by=m["location"], footprint=loc["footprint"],
                  history=m["history"], bound_candidate=m["candidate"], protection=request["protect"],
                  schedule_sha256=core.digest(test), active_enabled=enabled, intent=request["intent"],
                  scope="Only same-topology additions at the reported values. No application or artistic approval.")
    prepare = m.get("prepare",False)
    if not prepare:
        base = core.coords(obj.data.vertices)
        if test:
            source_contacts = _sample_isolated(obj,test,"source")
            atomic_json(job/"sculpt-contact-source.json", source_contacts)
            output["source_after_sampling"] = identity.diff(before, identity.snapshot(obj))
            open_source(m["source"])
            obj = core.target(m["object"])
            require(fresh(m,core.context(),obj)==before and not follow_differences(loc), "Stale pose source")
        if "proof" in rows[0]:
            surfaces = _original_surfaces(obj, rows[0])
    require(not identity.diff(before, identity.snapshot(obj)), "Original changed while checking the schedule")
    # Prove that the same small recipe the panel will use reproduces the
    # independently reopened file, before accepting any strength changes.
    additions = handoff._install(obj, rows, handoff._settings(rows, None), handoff._journal(obj))
    require(additions == prior["additions"] and core.digest(identity.snapshot(obj)) == cold["snapshot_sha256"]
            and eval_state(obj) == expected, "Reconstructed layers or evaluated state differ from the saved candidate")
    if prepare:
        output["summary"] = dict(layers=len(rows), reviewed=False, requires_live_check=True)
        return output
    _set_values(obj, rows, settings)
    require(not identity.diff(before, identity.baseline(obj,before,**additions)), "Rebuilt additions altered old data")
    reasons = output["reasons"]
    if guards and (not enabled or not settings[rows[0]["name"]]["strength"]):
        reasons.append("guard_disabled_or_zero")
    if "proof" in rows[0]:
        detail = _guard_surface(obj, rows[0], surfaces, request["protect"]["max_mm"])
        output["surface"] = detail
        reasons.extend("level_" + str(item["level"]) + ":" + why for item in detail for why in item["reasons"])
    else:
        c = delta_report(obj, before, {"added_keys":additions["added_keys"]}, loc, request, base,
                         additions=additions, allow_idle=bool(guards))
        output["geometry"] = {k:c[k] for k in ("coverage","layers","summed_full","protected_differences",
                                              "protection_passed") if k in c}
        reasons.extend(c["reasons"])
        if not c.get("comparable"):
            reasons.append("incomparable")
    reasons.extend(follow_differences(loc))
    if test:
        original = identity.snapshot(obj)
        actual = _sample_isolated(obj,test,"candidate",enabled)
        atomic_json(job/"sculpt-contact-candidate.json", actual)
        check = contacts.compare(source_contacts, actual)
        output["candidate_after_sampling"] = identity.diff(original, identity.snapshot(obj))
        # Discard temporary evaluation. Recreate the exact pending settings
        # from a fresh source, without ever serializing the test poses.
        open_source(m["source"])
        obj = core.target(m["object"])
        require(fresh(m,core.context(),obj)==before, "Source changed after pose sampling")
        reinstalled = handoff._install(obj, rows, settings, handoff._journal(obj))
        require(reinstalled == additions and not identity.diff(original,identity.snapshot(obj)) and
                not follow_differences(loc), "Isolated pose replay does not reproduce the pending state")
        output["contacts"] = check
        if not check["passed"]:
            reasons.append("contact_regression")
        if guards:
            primary = [r["contacts"][0] for r in check["rows"] if not r["pressure"]]
            if not any(r["before"] > 0 and r["after"] == 0 for r in primary):
                reasons.append("no_demonstrated_contact_improvement")
    require(not identity.diff(before, identity.baseline(obj,before,**additions)), "Protected data changed during checks")
    output.update(passed=not reasons, verified_ticket=ticket["digest"] if ticket and not reasons else None,
                  applied_state_sha256=core.digest(identity.snapshot(obj)), verified_values=settings,
                  summary=dict(layers=len(rows), requires_live_check=not bool(ticket),
                    regular=output.get("contacts",{}).get("summary",{}).get("regular",0),
                    pressure_failures=len(output.get("contacts",{}).get("pressure_failures",[]))))
    return output
