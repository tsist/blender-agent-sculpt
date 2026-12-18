"""Only the supervisor opens disk inputs. All mutations happen in an isolated job."""
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from protocol import Failure, ROOT, atomic_json, digest, read_json
from sculpt_contract import implementation, normalize

sys.path.insert(0, str(ROOT / "tools"))
from agent_sculpt_workflow_addon import core, evidence, identity


def load(item):
    return read_json(item["file"], expected_sha256=item["expected_sha256"])


def open_source(item):
    if bpy.ops.wm.open_mainfile(filepath=item["file"], load_ui=False, use_scripts=False) != {"FINISHED"}:
        raise Failure("VALIDATION_FAILED", "Could not open source")
    bpy.context.view_layer.update()
    if not Path(bpy.data.filepath).samefile(item["file"]):
        raise Failure("CONFLICT", "Unexpected file opened")


def require(condition, detail):
    if not condition:
        raise Failure("CONFLICT", detail)


def fresh(m, current, obj):
    snap = load(m["snapshot"])
    require(snap.get("version") == 1 and snap.get("action") == "snapshot" and
            snap.get("source") == m["source"] and snap.get("object") == obj.name and
            snap.get("context") == current and "target" in snap, "Stale or mismatched sculpt snapshot")
    before = snap["target"]["identity"]
    changed = identity.diff(before, identity.snapshot(obj))
    require(not changed, "Source mesh or dependencies changed: " + ", ".join(changed))
    return before


def read_location(m, obj, current):
    loc = load(m["location"])
    require(loc.get("version") == 1 and loc.get("action") == "locate" and
            loc.get("source") == m["source"] and loc.get("object") == obj.name and
            loc.get("snapshot") == m["snapshot"] and loc.get("context") == current,
            "Stale selection, object or source")
    # Rebuild from the original request. Never take the output indices on faith.
    request = {key: loc[key] for key in ("source", "object", "snapshot", "intent", "selection", "protect")}
    normalize({"manifest": request}, "sculpt.locate")
    found = resolve(obj, request)
    require(found["footprint"] == loc["result"]["footprint"] and
            found["selection"] == loc["result"]["selection"] and found["follow"] == loc["result"]["follow"],
            "Protection or selection no longer matches")
    return request, found


def resolve(obj, m):
    hits = None
    if m["selection"]["kind"] == "image":
        from agent_sculpt_workflow_addon import projection
        marks = m["selection"]["marks"]
        view = marks["view"]
        require(digest(view["image"]["file"]) == view["image"]["expected_sha256"], "Image bytes changed")
        hits = projection.pick(obj, m["source"], marks, load(view["report"]))
    return core.locate(obj, m["selection"], m["protect"], hits=hits)


def follow_differences(loc):
    reasons = []
    for previous in loc["follow"]:
        name = previous["name"]
        try:
            if identity.diff(previous, identity.snapshot(core.target(name))):
                reasons.append("follow_changed:" + name)
        except ValueError:
            reasons.append("follow_unavailable:" + name)
    return reasons


def delta_report(obj, before, m, loc, request, original, *, additions=None, allow_idle=False):
    from agent_sculpt_workflow_addon import coverage
    now = identity.snapshot(obj)
    changed = identity.diff(before, now)
    names = m.get("added_keys", [])
    reasons = []
    try:
        projected = identity.baseline(obj, before, **(additions or {"added_keys":names})) if names else now
        protected = identity.diff(before, projected)
    except ValueError as exc:
        protected = changed
        reasons.append(str(exc))
    if protected:
        reasons.append("protected_data_changed")
    reasons.extend(follow_differences(loc))
    common = dict(changed=changed, protected_differences=protected, candidate_identity=now, reasons=reasons,
                  scope="Stored control mesh and explicitly declared relative keys. "
                        "No evaluated surface, expression or artistic approval.")
    if "topology" in changed or "matrix_world" in changed or "mesh" in changed:
        return dict(common, comparable=False, protection_passed=False)
    if names and protected:
        return dict(common, comparable=False, protection_passed=False)
    actual = core.mix_delta(obj, names)
    allowed = loc["selection"]["allowed"]
    result = coverage.compare(obj.data, original, actual, allowed, obj.matrix_world,
                              mm_per_unit=core.millimeters())
    if not result["complete"]:
        reasons.append("incomplete_check")
    if not result["moved"] and not allow_idle:
        reasons.append("no_change")
    if result["maximum_mm"] > request["protect"]["max_mm"]:
        reasons.append("displacement_limit")
    for key in ("outside", "flips", "degenerate", "split_seams", "new_intersections"):
        if result[key]:
            reasons.append(key)
    layer_data = []
    summed_full = None
    if names:
        blocks = obj.data.shape_keys.key_blocks
        base = core.coords(obj.data.shape_keys.reference_key.data)
        summed = base.copy()

        def full_check(coordinates, label):
            # The currently visible mixture may hide an unsafe, muted layer.
            checked = result if np.array_equal(coordinates, actual) else coverage.compare(
                obj.data, original, coordinates, allowed, obj.matrix_world, mm_per_unit=core.millimeters())
            if checked["maximum_mm"] > request["protect"]["max_mm"]:
                reasons.append("displacement_limit:" + label)
            if not checked["complete"]:
                reasons.append("incomplete_check:" + label)
            for issue in ("outside", "flips", "degenerate", "split_seams", "new_intersections"):
                if checked[issue]:
                    reasons.append(issue + ":" + label)
            return dict(complete=checked["complete"], maximum_mm=checked["maximum_mm"],
                        moved_count=len(checked["moved"]), outside_count=len(checked["outside"]))

        for name in names:
            layer = blocks[name]
            full = core.coords(layer.data)
            ids = np.flatnonzero((full != base).any(axis=1))
            summed[ids] += full[ids].astype(float) - base[ids]
            outside = np.setdiff1d(ids, allowed)
            if len(outside):
                reasons.append("dormant_layer_outside:" + name)
            if not len(ids):
                reasons.append("empty_layer:" + name)
            layer_data.append(dict(name=name, strength=layer.value, muted=layer.mute,
                                   count=len(ids), outside=outside.tolist(), full=full_check(full, name)))
        summed_full = full_check(summed, "combined") if len(names) > 1 else layer_data[0]["full"]
    return dict(common, comparable=True, coverage=result, layers=layer_data,
                summed_full=summed_full, protection_passed=not reasons)


def execute(action, m, job):
    if action == "capture":
        from sculpt_live import capture
        return capture(m, job)
    open_source(m["source"])
    current = core.context()
    report = dict(version=1, action=action, context=current, **m)
    if action == "snapshot" and "object" not in m:
        report["inventory"] = core.inventory()
        return report
    obj = core.target(m["object"])
    if action == "snapshot":
        report["target"] = core.snapshot(obj)
        return report
    before = fresh(m, current, obj)
    if action == "contacts":
        from agent_sculpt_workflow_addon import contacts
        a = contacts.sample(m["test"], branch="source")
        atomic_json(job / "sculpt-contact-source.json", a)
        open_source(m["candidate"])
        require(core.context() == current, "Different contact inspection context")
        b = contacts.sample(m["test"], branch="candidate")
        atomic_json(job / "sculpt-contact-candidate.json", b)
        report["result"] = contacts.compare(a, b)
        return report
    if action == "visual":
        source_rigs = evidence.armatures(obj)
        open_source(m["candidate"])
        require(core.context() == current, "Different scene, view layer, frame or units")
        core.target(m["object"])
        rows, page = evidence.compare_views(m["source"], m["candidate"], m["views"], load, m["intent"],
                                            target=m["object"], source_rigs=source_rigs)
        report["result"] = {"views": rows, "view_conditions_matched": True, "artistic_approval": False}
        report["page"] = save_page(job, action, page)
        return report
    if action == "locate":
        report["result"] = resolve(obj, m)
        if report["result"]["image_hits"]:
            report["page"] = overlay(job, action, obj, m, report["result"])
        require(not identity.diff(before, identity.snapshot(obj)), "Target changed during image projection")
    else:
        request, loc = read_location(m, obj, current)
        if action == "handoff":
            from sculpt_live import verify
            report["result"] = verify(m, request, loc, obj, before, job)
            return report
        if action in ("edit", "redo", "pose-plan", "pose", "repair-plan", "repair", "migrate"):
            from sculpt_make import produce
            report["result"] = produce(action, m, request, loc, obj, before, job)
            return report
        if action == "compare":
            original = core.coords(obj.data.vertices)
            if "evaluated" in m:
                from agent_sculpt_workflow_addon import surface
                observed = surface.baseline(obj, loc["selection"]["allowed"])
            open_source(m["candidate"])
            require(current == core.context(), "Different scene, view layer, frame or units")
            if "evaluated" in m:
                spec = m["evaluated"]
                candidate = core.target(m["object"])
                old = identity.baseline(candidate, before, added_modifiers=[spec["modifier"]],
                                        added_drivers=[["OBJECT", spec["driver"], spec["index"]]],
                                        added_properties=[spec["enabled"], spec["strength"]])
                changes = identity.diff(before, old)
                result = surface.compare(candidate, observed, request["protect"]["max_mm"], spec["enabled"])
                result["protected_differences"] = changes
                result["reasons"].extend(follow_differences(loc))
                if changes:
                    result["reasons"].append("protected_data_changed")
                if result["reasons"]:
                    result["protection_passed"] = False
                report["result"] = result
                return report
            report["result"] = delta_report(core.target(m["object"]), before, m, loc, request, original)
            if loc["image_hits"] and report["result"].get("comparable"):
                open_source(m["source"])
                report["page"] = overlay(job, action, core.target(m["object"]), request, loc, report["result"])
        else:
            raise Failure("UNSUPPORTED", "Unknown sculpt operation")
    return report


def save_page(job, action, page):
    output = job / ("sculpt-" + action + ".html")
    with output.open("x", encoding="utf-8") as f:
        f.write(page)
    return dict(file=str(output), expected_sha256=digest(output))


def overlay(job, action, obj, m, loc, comparison=None):
    marks = m["selection"]["marks"]
    report = load(marks["view"]["report"])
    delta = comparison["coverage"] if comparison else {}
    diagram = evidence.diagram(obj, m["source"], marks, report, loc["selection"],
                               delta.get("moved", []), delta.get("outside", []))
    page = evidence.footprint(diagram, loc["image_hits"]["hits"], m["intent"],
                              comparison["protection_passed"] if comparison else None)
    return save_page(job, action, page)


def run(command, params, job):
    started = time.monotonic()
    manifest = normalize(params, command)["manifest"]
    action = command.split(".")[1]
    build = bpy.app.build_hash.decode()
    if bpy.app.version != (5, 3, 0) or build != "02f0899d78e3":
        raise Failure("UNSUPPORTED", "Agent Sculpt requires the verified Windows Blender 5.3.0 build")
    code = implementation(action)
    try:
        if action == "pinpoint":
            from sculpt_pinpoint import observe
            report = observe(manifest, job, code)
        else:
            report = execute(action, manifest, job)
        require(code == implementation(action), "Workflow changed while running, retry with a stable build")
        report.update(blender=bpy.app.version_string, build=build, implementation_sha256=code,
                      seconds=time.monotonic()-started)
        output = job / ("sculpt-" + action + ".json")
        atomic_json(output, report)
        result = report.get("result", {})
        info = dict(action=action, report=dict(file=str(output), expected_sha256=digest(output)),
                    context=report["context"], seconds=report["seconds"], gui_state="not_observed")
        if "page" in report:
            info["page"] = report["page"]
        if action == "pinpoint":
            info.update(report["status"])
        for key in ("protection_passed", "reasons", "footprint", "region_bounds_mm", "candidate",
                    "cold_open", "signature", "passed", "summary", "view_conditions_matched",
                    "replayed", "pending_redo", "verified_ticket", "preview_ready", "capture_snapshot"):
            if key in result:
                info[key] = result[key]
        if "selection" in result:
            info["stats"] = result["selection"]["stats"]
        if "inventory" in report:
            info["object_count"] = len(report["inventory"])
        if "target" in report:
            ident = report["target"]["identity"]
            info.update(object=ident["name"], vertices=ident["vertices"], risks=ident["risks"])
        if action == "capture":
            info.update(source=report["source"], snapshot=result["capture_snapshot"],
                        gui_state="saved_and_reopened", session_id=result["session_id"])
        return info
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise Failure("VALIDATION_FAILED", str(exc)) from exc
