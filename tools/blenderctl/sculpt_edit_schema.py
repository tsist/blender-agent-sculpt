"""Manifest vocabulary for bounded, independently replayable control-cage layers."""
from scene_contract import NAME, BOOL, VEC, enum, array, integer, number, obj, validate
from protocol import Failure
from sculpt_pose_schema import SPEC as POSE, normalize as pose_normalize

INDEX = integer(0, 2_147_483_647)
POS = number(.000001, 1e5)
RATIO = number(0, 1)
INDICES = {**array(INDEX, 1, 50000), "uniqueItems": True}
COMMON = {"id":NAME, "seeds":INDICES, "reach_mm":POS}


def stroke(kind, fields):
    return obj({**COMMON, "op":{"const":kind}, **fields}, ["id", "op", *fields])


BRUSH = stroke("native", {
    "brush":enum("Draw", "Crease Sharp", "Smooth"), "direction":enum("NORMAL", "INVERT"),
    "radius_mm":POS, "strength":RATIO, "normal":VEC, "trajectory_mm":array(VEC, 1, 256)})
BRUSH["properties"]["mask"] = INDICES
STROKE = {"oneOf":[
    stroke("move", {"delta_mm":VEC}),
    stroke("offsets", {"points":array(obj({"index":INDEX, "delta_mm":VEC}), 1, 50000)}),
    stroke("taper", {"origin_mm":VEC, "axis":VEC, "reduction":number(-1, .999)}),
    stroke("normal", {"distance_mm":number(-1e5,1e5)}),
    stroke("smooth", {"factor":RATIO, "iterations":integer(1, 32)}),
    BRUSH,
]}
LAYER = obj({"name":NAME, "strength":RATIO, "enabled":BOOL,
             "strokes":array(STROKE, 1, 48), "guard":POSE}, ["name", "strokes"])
LAYERS = array(LAYER, 1, 16)
REVISION = obj({"layer":NAME, "stroke":NAME, "operation":enum("replace","insert_after"),
                "value":STROKE})


def validate_layers(layers):
    validate(layers, LAYERS)
    if len({x["name"] for x in layers}) != len(layers):
        raise Failure("INVALID_REQUEST", "Duplicate layer name")
    if sum(len(x["strokes"]) for x in layers) > 96:
        raise Failure("RESOURCE_LIMIT", "Up to 96 strokes per job")
    for layer in layers:
        if "guard" in layer:
            pose_normalize(layer["guard"])
            if layer["guard"]["layer"] != layer["name"]:
                raise Failure("INVALID_REQUEST", "Trigger layer differs from key name")
        strokes = layer["strokes"]
        if len({s["id"] for s in strokes}) != len(strokes):
            raise Failure("INVALID_REQUEST", "Duplicate stroke ID in layer")
        for s in strokes:
            if "reach_mm" in s and "seeds" not in s:
                raise Failure("INVALID_REQUEST", "Falloff needs seed anchors")
            if s["op"] == "offsets" and len({p["index"] for p in s["points"]}) != len(s["points"]):
                raise Failure("INVALID_REQUEST", "Duplicate vertex in offsets")
    return layers


def revise(layers, change):
    from copy import deepcopy
    layers = deepcopy(validate_layers(layers))
    layer = next((x for x in layers if x["name"] == change["layer"]), None)
    if layer is None:
        raise Failure("INVALID_REQUEST", "Missing layer in checkpoint")
    strokes = layer["strokes"]
    index = next((i for i, s in enumerate(strokes) if s["id"] == change["stroke"]), None)
    if index is None:
        raise Failure("INVALID_REQUEST", "Missing stroke in layer")
    if change["operation"] == "replace":
        if change["value"]["id"] != change["stroke"]:
            raise Failure("INVALID_REQUEST", "Replacement must keep the original stroke ID")
        strokes[index] = change["value"]
    else:
        strokes.insert(index+1, change["value"])
    return validate_layers(layers)
