"""Strict, disk-only requests for the Agent Sculpt workbench (legacy review is separate)."""
import hashlib
import json
from pathlib import Path
from protocol import Failure, ROOT
from exchange_contract import descriptor
from node_contract import FILE
from scene_contract import BOOL, NAME, VEC, array, enum, integer, number, obj, validate
from sculpt_actions import ACTIONS, SCULPT_COMMANDS
import sculpt_contact_schema as contact
import sculpt_pose_schema as pose
import sculpt_repair_schema as repair
from sculpt_edit_schema import LAYERS, REVISION, validate_layers

MIB = 1 << 20
MAX_BLEND = 4096 * MIB
MAX_RECORD = 128 * MIB
MAX_PNG = 128 * MIB
TEXT = {"type": "string", "minLength": 1, "maxLength": 4096, "pattern": r"^[^\x00]+$"}
INDEX = integer(0, 2_147_483_647)
IDS = {**array(INDEX, 0, 250000), "uniqueItems": True}
MM = number(0, 1e6)
XY = array(number(0, 65535), 2, 2)
VIEW = obj({"report": FILE, "image": FILE, "tile": integer(0, 31)}, ["report", "image"])
PAIR = obj({"role": enum("overall", "detail", "holdout", "material"), "before": VIEW, "after": VIEW})
MARKS = obj({
    "view": VIEW, "points": array(XY, 1, 1024), "polygon": array(XY, 3, 128),
    "spacing_px": integer(1, 256), "material": NAME, "group": NAME,
    "min_weight": number(0, 1), "depth_mm": array(number(), 2, 2),
    "axis": enum("X", "Y", "Z"),
}, ["view"])
SELECTION = obj({
    "kind": enum("indices", "selected", "seeds", "group", "mask", "face_set", "image", "bounds"),
    "indices": IDS, "group": NAME, "face_set": integer(1, 2147483647),
    "radius_mm": MM, "falloff_mm": MM, "boundary_mm": MM, "fixed": IDS, "limit": IDS,
    "bounds_mm": array(VEC, 2, 2), "stop_seams": BOOL, "stop_sharp": BOOL,
    "stop_material": BOOL, "coincident": enum("separate", "match_uv"),
    "max_vertices": integer(1, 250000), "marks": MARKS,
}, ["kind"])
PROTECTION = obj({
    "max_mm": number(1e-9, 1e6), "fixed_groups": array(NAME, 1, 128),
    "fixed_materials": array(NAME, 1, 128), "permitted_group": NAME,
    "permitted_material": NAME, "max_components": integer(1, 256),
    "follow": array(NAME, 1, 128), "acknowledge_hidden": TEXT,
}, ["max_mm"])
BASE = {"source": FILE, "object": NAME}
SCOPE = {**BASE, "snapshot": FILE}
LOCATED = {**SCOPE, "location": FILE}
EVALUATED = obj({"modifier": NAME, "enabled": NAME, "strength": NAME,
                 "driver": TEXT, "index": integer(0, 64)})
HASH = {"type":"string", "minLength":64, "maxLength":64, "pattern":"^[a-f0-9]{64}$"}
VALUE = obj({"enabled": BOOL, "strength": number(0, 1)})
SETTINGS = {"type":"object","propertyNames":NAME,"additionalProperties":VALUE,
            "minProperties":1, "maxProperties":16}
TICKET = obj({"session_id":{"type":"string","pattern":"^[a-f0-9]{32}$","maxLength":32},
              "revision":integer(1,2147483647), "settings":SETTINGS,
              **{k:HASH for k in ("source_sha256","selection_sha256","candidate_sha256","layers_sha256",
                                  "preview_sha256","digest")}})
BOX = array(integer(0, 16384), 4, 4)
MARK_REGION = obj({k: v for k, v in SELECTION["properties"].items()
                   if k not in {"kind", "marks", "group", "indices", "face_set", "bounds_mm"}}, [])
PINPOINT = obj({
    "intent": TEXT, "scope": enum("point", "part", "between", "area"),
    "references": array(TEXT, 1, 16), "purpose": enum("review", "measurement", "holdout"),
    "source": FILE, "view": VIEW, "external": FILE,
    "coordinates": enum("original", "chat", "unknown"), "point": XY, "polygon": array(XY, 3, 128),
    "display": obj({"image": FILE, "content": BOX, "crop": BOX}, ["image", "content"]),
    "object": NAME, "budget": integer(1, 2048), "spacing_px": integer(1, 64),
    "receiver": enum("hard_surface", "sculpt"), "region": MARK_REGION, "protect": PROTECTION,
    "review_sha256": HASH,
}, ["intent", "scope"])
MANIFESTS = {
    "pinpoint": PINPOINT,
    "capture": obj({"session": FILE}),
    "handoff": obj({**LOCATED, "candidate": FILE, "history": FILE, "test":contact.SPEC,
                    "settings":SETTINGS, "ticket":TICKET, "prepare":BOOL}, [*LOCATED, "candidate", "history"]),
    "edit": obj({**LOCATED, "layers": LAYERS}),
    "redo": obj({**LOCATED, "history": FILE, "revision": REVISION}),
    "pose-plan": obj({**LOCATED, "pose": pose.SPEC}),
    "pose": obj({**LOCATED, "pose": pose.SPEC}),
    "contacts": obj({**SCOPE, "candidate": FILE, "test": contact.SPEC}),
    "repair-plan": obj({**LOCATED, "repair": repair.SPEC}),
    "repair": obj({**LOCATED, "repair": repair.SPEC}),
    "migrate": obj({**LOCATED, "history": FILE, "repair_record": FILE, "candidate": FILE}),
    "visual": obj({**SCOPE, "candidate": FILE, "intent": TEXT, "views": array(PAIR, 3, 4)}),
    "snapshot": obj({**BASE, "intent": TEXT}, ["source"]),
    "locate": obj({**SCOPE, "intent": TEXT, "selection": SELECTION, "protect": PROTECTION}),
    "compare": obj({**LOCATED, "candidate": FILE,
                    "evaluated": EVALUATED,
                    "added_keys": {**array(NAME, 1, 32), "uniqueItems": True}},
                   [*LOCATED, "candidate"]),
}
CONTRACTS = {"sculpt." + k: obj({"manifest": schema}) for k, schema in MANIFESTS.items()}


def descriptors(m):
    for pair in m.get("views", []):
        for side in ("before", "after"):
            yield pair[side]["report"], ".json", MAX_RECORD
            yield pair[side]["image"], ".png", MAX_PNG
    for key in ("source", "candidate"):
        if key in m:
            yield m[key], ".blend", MAX_BLEND
    for key in ("snapshot", "location", "history", "repair_record", "session"):
        if key in m:
            yield m[key], ".json", MAX_RECORD
    for image in (m.get("external"), m.get("display", {}).get("image")):
        if image:
            suffix = Path(image["file"]).suffix.lower()
            if suffix not in (".png", ".jpg", ".jpeg"):
                raise Failure("INVALID_REQUEST", "Use PNG or JPEG for external images")
            yield image, suffix, MAX_PNG
    view = m.get("view") or m.get("selection", {}).get("marks", {}).get("view")
    if view:
        yield view["report"], ".json", MAX_RECORD
        yield view["image"], ".png", MAX_PNG


def normalize(params, command):
    if command not in CONTRACTS:
        raise Failure("UNSUPPORTED", "Unknown sculpt operation")
    validate(params, CONTRACTS[command])
    m = params["manifest"]
    if command == "sculpt.pinpoint":
        if ("point" in m and "polygon" in m) or ("external" in m and ("view" in m or "source" in m)):
            raise Failure("INVALID_REQUEST", "One mark and one image origin per record")
        if ("region" in m or "protect" in m) and m.get("receiver") != "sculpt":
            raise Failure("INVALID_REQUEST", "Protection belongs to the sculpt receiver")
    if command == "sculpt.handoff":
        if m.get("prepare") and ("ticket" in m or "settings" in m):
            raise Failure("INVALID_REQUEST", "Prepare reads the original candidate only")
        if "ticket" in m and m.get("settings") != m["ticket"]["settings"]:
            raise Failure("CONFLICT", "Settings must exactly match the pending live preview")
        for item in (m.get("settings"), m.get("ticket", {}).get("settings")):
            if item is not None:
                if not 1 <= len(item) <= 16:
                    raise Failure("INVALID_REQUEST", "Expected 1 to 16 layer settings")
                for name, value in item.items():
                    validate(name, NAME)
                    validate(value, VALUE)
    if "layers" in m:
        validate_layers(m["layers"])
    if "test" in m:
        contact.normalize(m["test"])
        if m["test"]["object"] != m["object"]:
            raise Failure("INVALID_REQUEST", "Contact schedule must target the snapshot object")
    for route, schema in (("pose", pose), ("repair", repair)):
        if route in m:
            schema.normalize(m[route])
            if command == "sculpt." + route and "signature" not in m[route]:
                raise Failure("INVALID_REQUEST", "Obtain a fresh " + route + "-plan signature first")
    if "evaluated" in m and "added_keys" in m:
        raise Failure("INVALID_REQUEST", "Review the post-subdivision modifier independently")
    if len(json.dumps(m, ensure_ascii=False, allow_nan=False).encode()) > 12 * MIB:
        raise Failure("INVALID_REQUEST", "Sculpt request exceeds 12 MiB")
    for item, ext, size in descriptors(m):
        descriptor(item, size)
        if Path(item["file"]).suffix.lower() != ext:
            raise Failure("INVALID_REQUEST", "Expected " + ext + " input")
    if "candidate" in m and Path(m["candidate"]["file"]).samefile(m["source"]["file"]):
        raise Failure("INVALID_REQUEST", "The candidate must be a separate file")
    if "selection" in m:
        s = m["selection"]
        if ("marks" in s) != (s["kind"] == "image"):
            raise Failure("INVALID_REQUEST", "Image mode requires marks and a captured view")
        if s["kind"] == "image":
            marks = s["marks"]
            if ("points" in marks) == ("polygon" in marks):
                raise Failure("INVALID_REQUEST", "Provide either image points or one lasso")
            if ("axis" in marks) != ("depth_mm" in marks) or ("min_weight" in marks and "group" not in marks):
                raise Failure("INVALID_REQUEST", "Incomplete layer constraints")
            if "indices" in s or "group" in s or "face_set" in s:
                raise Failure("INVALID_REQUEST", "Seed inputs cannot override image hits")
    return params


def protect_inputs(request, guards, checkpoint):
    from protocol import digest, read_json
    from reviews import protect
    result = {}
    manifest = request["params"]["manifest"]
    for item, _, size in descriptors(manifest):
        protect(item, guards, checkpoint, max_bytes=size)
        result[item["file"]] = item["expected_sha256"]
    if "location" in manifest:
        where = manifest["location"]
        previous = read_json(where["file"], expected_sha256=where["expected_sha256"])
        if not isinstance(previous, dict) or any(
                previous.get(k) != manifest[k] for k in ("source", "snapshot", "object")):
            raise Failure("CONFLICT", "Location is for a different target")
        recipe = {k: previous.get(k) for k in ("source", "object", "snapshot", "intent", "selection", "protect")}
        normalize({"manifest": recipe}, "sculpt.locate")
        for item, _, size in descriptors(recipe):
            if item["file"] not in result:
                protect(item, guards, checkpoint, max_bytes=size)
                result[item["file"]] = item["expected_sha256"]
            elif result[item["file"]] != item["expected_sha256"]:
                raise Failure("CONFLICT", "Inconsistent selection input hashes")
    # A replay refers to an independently saved version. Guard both the actual
    # geometry and its cold receipt, even though only the history is top-level.
    for field in ("history", "repair_record"):
        if field not in manifest:
            continue
        link = manifest[field]
        previous = read_json(link["file"], expected_sha256=link["expected_sha256"])
        if (not isinstance(previous, dict) or
                any(previous.get(k) != manifest[k] for k in ("source", "object")) or
                previous.get("action") not in (("repair",) if field == "repair_record" else
                    (("edit", "redo", "pose") if request["command"] == "sculpt.handoff" else ("edit", "redo")))):
            raise Failure("CONFLICT", "Incompatible " + field)
        # Bind the full historical report to the supervisor's accepted job, the
        # input manifest and the exact pre-save recipe, even for older cold receipts.
        folder = Path(link["file"]).resolve().parent
        if Path(link["file"]).name != "sculpt-" + previous["action"] + ".json":
            raise Failure("CONFLICT", "Expected an original job history, not a renamed report")
        for title in ("request.json", "result.json", "sculpt-preflight.json"):
            p = folder / title
            if not p.is_file() or p.is_symlink() or p.stat().st_size > MAX_RECORD:
                raise Failure("CONFLICT", "Missing or invalid historical record: " + title)
            item = {"file":str(p), "expected_sha256":digest(p, checkpoint)}
            protect(item, guards, checkpoint, max_bytes=MAX_RECORD)
            result[str(p)] = item["expected_sha256"]
        final = read_json(folder / "result.json")
        command = "sculpt." + previous["action"]
        original = read_json(folder / "request.json")
        if (final.get("ok") is not True or final.get("command") != command or
                final["data"].get("report") != link or original.get("command") != command or
                not original.get("params", {}).get("manifest") or
                any(previous.get(k) != v for k,v in original["params"]["manifest"].items())):
            raise Failure("CONFLICT", "Historical report or original inputs differ from the accepted job")
        payload = previous.get("result")
        if not isinstance(payload, dict) or payload.get("cold_open") is not True:
            raise Failure("CONFLICT", "An independently reopened version is required")
        for key, title, size in (("candidate", "sculpt-candidate.blend", MAX_BLEND),
                                 ("cold_report", "sculpt-cold.json", MAX_RECORD)):
            item = payload.get(key)
            validate(item, FILE)
            descriptor(item, size)
            if Path(item["file"]).resolve() != Path(link["file"]).resolve().parent / title:
                raise Failure("CONFLICT", "Historical evidence must be kept with its job")
            if item["file"] not in result:
                protect(item, guards, checkpoint, max_bytes=size)
                result[item["file"]] = item["expected_sha256"]
            elif result[item["file"]] != item["expected_sha256"]:
                raise Failure("CONFLICT", "Inconsistent history hashes")
    return result


def accept_candidate(request, job, result, checkpoint):
    """Publish only the job-owned file after the supervisor has checked its inputs."""
    import os
    from protocol import digest, read_json
    action = request["command"].split(".")[1]
    if action not in ("edit", "redo", "pose", "repair", "migrate"):
        raise Failure("CONFLICT", "Unexpected candidate-producing action")
    staging, final = job / "unverified.blend", job / "sculpt-candidate.blend"
    desc = result["report"]
    if Path(desc["file"]) != job / ("sculpt-" + action + ".json"):
        raise Failure("CONFLICT", "Unexpected report path")
    doc = read_json(desc["file"], expected_sha256=desc["expected_sha256"])
    payload = doc["result"]
    candidate = result["candidate"]
    cold = payload["cold_report"]
    if (payload.get("candidate") != candidate or Path(candidate["file"]) != final or
            Path(cold["file"]) != job / "sculpt-cold.json" or
            doc["action"] != action or doc["implementation_sha256"] != implementation(action) or
            not payload["cold_open"] or not result["cold_open"] or
            os.path.lexists(final) or not staging.is_file() or staging.is_symlink()):
        raise Failure("CONFLICT", "Candidate or implementation changed before acceptance")
    evidence = read_json(cold["file"], expected_sha256=cold["expected_sha256"])
    if (evidence["ok"] is not True or evidence["action"] != action or
            evidence["sha256"] != candidate["expected_sha256"] or
            evidence["sha256"] != digest(staging, checkpoint)):
        raise Failure("CONFLICT", "Cold evidence does not match the pending file")
    checkpoint()
    # Windows rename fails rather than overwriting an existing file.
    staging.rename(final)


def implementation(action=None):
    folder = ROOT / "tools" / "agent_sculpt_workflow_addon"
    paths = [*folder.glob("*.py"), folder / "blender_manifest.toml",
             *Path(__file__).parent.glob("sculpt_*.py")]
    if action == "contacts":
        # Only the pose sampling worker and its data contract are used by
        # a long read-only measurement, regardless of unrelated editing tools.
        names = {"__init__.py","core.py","identity.py","contacts.py","sculpt_contact_schema.py",
                 "blender_manifest.toml","sculpt_workflow.py","sculpt_contract.py","sculpt_actions.py"}
        paths = [p for p in paths if p.name in names]
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()
