"""One explicitly scoped patch on an unrigged, independent triangle mesh."""
from protocol import Failure
from scene_contract import array, enum, integer, number, obj, validate

SPEC = obj({
    "kind": enum("seam", "hole", "bridge"),
    "max_span_mm": number(1.e-6, 10000),
    "evidence": {"type": "string", "minLength": 1, "maxLength": 2048,
                 "pattern": r"^[^\x00]+$"},
    "faces": {**array(integer(0, 2147483647), 2, 2), "uniqueItems": True},
    "signature": {"type": "string", "pattern": "^[0-9a-f]{64}$",
                  "minLength": 64, "maxLength": 64},
}, ["kind", "max_span_mm", "evidence"])


def normalize(spec):
    validate(spec, SPEC)
    if not spec["evidence"].strip():
        raise Failure("INVALID_REQUEST", "repair requires explicit evidence for the intended change")
    if ("faces" in spec) != (spec["kind"] == "bridge"):
        raise Failure("INVALID_REQUEST", "exactly two explicit faces are required only for a bridge")
    if "faces" in spec and len(set(spec["faces"])) != 2:
        raise Failure("INVALID_REQUEST", "duplicate bridge face")
    return spec
