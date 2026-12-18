"""Read-only view records. The mark request and the receiver never share authority."""
from pathlib import Path

import bpy

from protocol import Failure, atomic_json, digest
from sculpt_contract import normalize
from sculpt_workflow import execute, load, open_source
from agent_sculpt_workflow_addon import core, evidence, mark_evidence, mark_sampling, projection
import sculpt_scope as edit_scope


def ref(path):
    return {"file": str(path), "expected_sha256": digest(path)}


def _receipt(job, name, payload):
    path = job / name
    atomic_json(path, payload)
    return ref(path)


def _receiver(m, job, obj, view, report, hits, affected):
    source = m["source"]
    faces = list(dict.fromkeys(hit["source_face"] for hit in hits["hits"]))
    if m["receiver"] == "hard_surface":
        lookup = dict(object=obj.name, selector=dict(kind="indices", domain="FACE", indices=faces))
        fresh = edit_scope.face_selection(obj, faces)
        if (fresh["object"] != obj.name or fresh.get("selection_history", fresh["indices"]) != faces or fresh["affected"] != affected or
                fresh["mesh"] != obj.data.name):
            raise ValueError("Receiver scope changed")
        # These are control face outlines, including hidden portions, not the evaluated surface.
        world = obj.matrix_world
        outline = [view.screen([world @ obj.data.vertices[i].co for i in obj.data.polygons[f].vertices]).tolist()
                   for f in faces]
        return dict(kind="hard_surface", allowed_faces=faces, representation="source FACE",
                    lookup=lookup, receipt=_receipt(job, "flow-selection.json", fresh),
                    region_sha256=fresh["region_sha256"], affected=fresh["affected"]), {"faces": outline}

    if "protect" not in m:
        raise ValueError("Supply a sculpt protection policy")
    base = dict(source=source, object=obj.name, intent=m["intent"])
    normalize({"manifest": base}, "sculpt.snapshot")
    snap = execute("snapshot", base, job)
    descriptor = _receipt(job, "sculpt-snapshot.json", snap)
    marks = dict(view=m["view"], points=[hit["pixel"] for hit in hits["hits"]])
    recipe = dict(**base, snapshot=descriptor, protect=m["protect"],
                  selection=dict(kind="image", marks=marks, **m.get("region", {})))
    normalize({"manifest": recipe}, "sculpt.locate")
    loc = execute("locate", recipe, job)
    result = loc["result"]
    # execute reopens the protected file. No RNA pointer survives that boundary.
    reopened = core.target(base["object"])
    if result["image_hits"] != hits or edit_scope.affected(reopened) != affected:
        raise ValueError("Receiver hits or object users changed")
    selection = result["selection"]
    diagram = evidence.diagram(reopened, source, marks, report, selection)
    return dict(kind="sculpt", snapshot=descriptor, receipt=_receipt(job, "sculpt-locate.json", loc),
                page=loc["page"], footprint=result["footprint"], policy=m["protect"],
                seeds=hits["seeds"], core=selection["core"], falloff=selection["falloff"],
                allowed=selection["allowed"], fixed=selection["fixed"], outside_fixed=result["rest_fixed_count"],
                follow=[x["name"] for x in result["follow"]], affected=affected,
                display=diagram["mode"]), diagram["roles"]


def observe(m, job, code):
    status = dict(stage="annotation", reasons=[], edit_authorized=False)
    record = dict(version=1, schema="blender.view-mark/1", action="pinpoint", request=m, status=status,
                  purpose=m.get("purpose", "review"), origin="top-left", context=None,
                  camera=None, original_mark=None, measurement=None, reshoot=None)
    board, roles, rect = None, None, None

    def finish(*reasons):
        status["reasons"] = list(dict.fromkeys(reasons))
        if reasons and "source" in m and reasons[0] not in {
                "holdout_only", "inspect_echo_first", "object_only_no_mesh_scope", "confirm_object"}:
            preset = (record["camera"] or {}).get("preset", "")
            record["reshoot"] = dict(command="preview", views=["front" if preset == "RIGHT" else "right", "front_3q"],
                                     mode="solid", isolate=False, references=m.get("references", []),
                                     instruction="Keep both sides visible. Re-read the new report and mark afresh.")
        if board is not None and record["original_mark"] is not None:
            for filename, overlay in [("echo", None), ("selection", roles)]:
                if filename == "selection" and not roles:
                    continue
                path = job / (filename+".png")
                mark_evidence.echo(board, record["original_mark"], record["alignment"]["uncertainty_px"],
                                   overlay, path, rect)
                record[filename+"_image"] = ref(path)
                status[filename+"_image"] = ref(path)
        return record

    # Fail closed. External images and reserved validation data cannot become
    # Blender ray inputs. No fitting inputs are exported by default.
    if record["purpose"] == "holdout":
        return finish("holdout_only")
    if "external" in m:
        board = mark_evidence.rgb(m["external"], 4096)
        record["original_wh"] = list(board.shape[1::-1])
        record["alignment"], record["original_mark"] = mark_evidence.register(m, board)
        return finish("external_no_projection")
    if "view" not in m or "source" not in m:
        return finish("text_or_unbound_view")
    view_ref = m["view"]
    report = load(view_ref["report"])
    tile_id = view_ref.get("tile", 0)
    if tile_id >= len(report["tiles"]):
        return finish("invalid_tile")
    tile = report["tiles"][tile_id]
    out = report["output_png"]
    record["original_wh"] = [out["width"], out["height"]]
    record["camera"] = dict(tile, framing=report["framing"], tile_index=tile_id,
                            preview_version=report["preview_version"], host=report["blender_build"],
                            scene=report["scene"], view_layer=report["view_layer"],
                            source_sha256=report["source_sha256"], pose=tile.get("projection_record", {}).get("sculpt_pose"))
    rect = tile["rect"]
    if not out.get("sha256") or not tile.get("projection_record"):
        return finish("recapture_with_projection_and_png_digest")
    if (Path(report["report_file"]).resolve() != Path(view_ref["report"]["file"]).resolve() or
            Path(out["file"]).resolve() != Path(view_ref["image"]["file"]).resolve() or
            out["sha256"] != view_ref["image"]["expected_sha256"] or tile["index"] != tile_id):
        return finish("view_bundle_mismatch")
    board = mark_evidence.rgb(view_ref["image"], 2048)
    if list(board.shape[1::-1]) != record["original_wh"]:
        return finish("image_size_mismatch")
    if not ("point" in m or "polygon" in m):
        return finish("text_needs_agent_landmark")
    alignment, mark = mark_evidence.register(m, board)
    record.update(alignment=alignment, original_mark=mark)
    if mark is None:
        return finish(alignment["reason"])
    open_source(m["source"])
    record["context"] = core.context()
    try:
        view = projection.View(m["source"], view_ref, report)
    except (ValueError, IndexError, KeyError) as exc:
        return finish(str(exc))
    try:
        for xy in [mark["point"]] if "point" in mark else mark["polygon"]:
            view.ray(xy)
        status["stage"] = "candidate"
        sample, points = mark_sampling.sample(view, mark, alignment["uncertainty_px"],
                                              m.get("budget", 2048), m.get("spacing_px", 8))
    except ValueError as exc:
        record["measurement"] = None
        return finish(str(exc))
    record["sampling"] = sample
    record["visibility_blockers"] = mark_sampling.blockers(tile)
    candidates = sorted(sample["candidate_objects"])
    status["objects"] = candidates
    reasons = list(sample["reasons"])
    if record["visibility_blockers"]:
        reasons.append("unproven_foreground")
    if m["scope"] == "between":
        reasons.append("relationship_only")
    if m["scope"] == "area" and "polygon" not in mark:
        reasons.append("area_needs_boundary")
    if m["scope"] == "point" and "polygon" in mark:
        reasons.append("point_needs_anchor")
    if not candidates or reasons:
        return finish(*reasons or ["no_visible_object"])
    name = candidates[0]
    if "object" in m and m["object"] != name:
        return finish("different_front_object")
    obj = core.target(name)
    affected = edit_scope.affected(obj)
    record["affected"] = affected
    try:
        hits = mark_sampling.trace(obj, m["source"], view_ref, report, points)
    except (ValueError, RuntimeError) as exc:
        return finish("source_face_unproven", str(exc))
    record["hits"] = hits
    if record["purpose"] == "measurement":
        record["measurement"] = dict(original_mark=mark, view=view_ref, camera=record["camera"],
                                     uncertainty_px=alignment["uncertainty_px"])
    if m.get("object") != name:
        return finish("confirm_object")
    if m["scope"] == "part":
        return finish("object_only_no_mesh_scope")
    status["stage"] = "located"
    if "receiver" not in m:
        return finish()
    review = core.digest(dict(implementation=code, request={k:v for k,v in m.items() if k != "review_sha256"},
                              mapping=mark, hits=hits, affected=affected, sampling=sample))
    status["review_sha256"] = review
    if review != m.get("review_sha256"):
        return finish("review_changed" if "review_sha256" in m else "inspect_echo_first")
    try:
        record["preview"], roles = _receiver(m, job, obj, view, report, hits, affected)
    except (ValueError, RuntimeError, Failure) as exc:
        return finish("receiver_refused", str(exc))
    status["stage"] = "selection_preview"
    return finish()
