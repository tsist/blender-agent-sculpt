"""Offline strength suggestions for an existing studio query. Never edits or commits."""
import argparse
import hashlib
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np


def project_root():
    """Locate the companion CLI in a checkout or via an explicit absolute path."""
    configured = os.environ.get("BLENDER_AGENT_SCULPT_ROOT")
    if configured:
        root = Path(configured).expanduser()
        if not root.is_absolute():
            raise RuntimeError("BLENDER_AGENT_SCULPT_ROOT must be an absolute path")
        roots = (root.resolve(),)
    else:
        roots = Path(__file__).resolve().parents
    for root in roots:
        if ((root / "tools" / "agent_sculpt_batch").is_dir()
                and (root / "tools" / "sculpt_studio").is_dir()
                and (root / "blenderctl.ps1").is_file()):
            return root
    raise RuntimeError(
        "Set BLENDER_AGENT_SCULPT_ROOT to the repository containing "
        "blenderctl.ps1, tools/agent_sculpt_batch and tools/sculpt_studio"
    )


PROJECT = project_root()
sys.path.insert(0, str(PROJECT / "tools"))
from agent_sculpt_batch.mesh import Cage, require, number
from sculpt_studio.edges import Engine
from sculpt_studio import common


def check_version(reply, version):
    require(reply.get("action") == "query" and reply.get("ok") and
            reply.get("usable") and not reply.get("stale"), "Expected a valid studio query")
    state = reply["current"]
    require(not state.get("pending") and state["implementation"] == common.code()
            and state["build"] == common.BUILD, "Need a stable same-build query")
    require(state["version"] == version == reply["input_version"], "Wrong version")
    common.validate_file(state["good"])
    folder = Path(reply["report"]["file"]).parent.parent
    ledger = common.state(folder)
    require(not ledger["pending"] and ledger["version"] == version and
            ledger["code"] == state["implementation"] and ledger["good"] == state["good"]
            and ledger["receipts"][reply["id"]]["summary"]["report"] == reply["report"],
            "Query no longer matches this session")
    return folder


def load_cage(reply, version, spec_file=None):
    check_version(reply, version)
    desc = reply["report"]
    raw = Path(desc["file"]).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == desc["expected_sha256"], "Query report changed")
    mesh = json.loads(raw)
    require(mesh["input_version"] == version, "Query report version mismatch")
    info = mesh["snapshot"]["identity"]
    detail = mesh.get("detail", {})
    vertices = detail.get("vertices", [])
    faces = detail.get("faces", [])
    for items, label in [(vertices, "vertices"), (faces, "faces")]:
        require(len(items) == info[label] and all(i == row[0] for i, row in enumerate(items)),
                "Need full query detail in index order, missing " + label)
    edges = [(i, j) for i, row in enumerate(vertices) for j in row[9] if i < j]
    require(len(edges) == info["edges"], "Missing edge data")
    loops = [i for f in faces for i in f[3]]
    attrs = {}
    if mesh["native_face_sets"]:
        attrs["face_set"] = np.asarray([f[2] for f in faces])
    # A stored query report contains resolved IDs, not the criteria. Bind a group
    # request to the original manifest by its content-derived receipt ID.
    groups, specs = {}, {}
    if spec_file:
        raw_spec = spec_file.read_bytes()
        require(reply["id"] == "g"+hashlib.sha256(raw_spec).hexdigest()[:32],
                "Group query ID must match the original manifest digest")
        specs = json.loads(raw_spec).get("regions", {})
    for label, spec in specs.items():
        if "group" in spec:
            members = np.zeros(len(vertices), dtype=bool)
            members[mesh["regions"][label]["ids"]] = True
            groups[spec["group"], spec.get("threshold", 1e-6)] = members

    def group(label, threshold):
        require((label, threshold) in groups, "Need --query-spec with group and threshold: "+label)
        return groups[label, threshold].copy()

    return Cage([v[1:4] for v in vertices], edges, loops,
                np.cumsum([0] + [len(row[3]) for row in faces[:-1]]),
                matrix=np.asarray(info["matrix_world"])[:3, :3],
                native_mask=[v[7] for v in vertices], hidden=[v[8] for v in vertices],
                attributes=attrs, group=group)


def suggest(cage, body, adjustable, minimum):
    """Keep every step and constraint. Only reduce opted-in strengths on stretch errors."""
    require(0 < minimum < 1, "Minimum is a fraction in (0,1)")
    proposed = deepcopy(body)
    steps = proposed["steps"]
    engine = Engine(cage, proposed["config"])
    indexed = {s["id"]: (i, s) for i, s in enumerate(steps)}
    require(0 < len(steps) <= 256 and len(indexed) == len(steps), "Invalid step list")
    require(adjustable and set(adjustable) <= indexed.keys(), "Unknown adjustable step")
    for key in adjustable:
        require(indexed[key][1]["kind"] in {"align", "field", "project", "width", "smooth", "arc_relax"},
                "Only adjust named field, project or line steps")
    changes = []
    # Each retry advances beyond the previous failing step. No skipped blocks.
    while True:
        try:
            _, _, plan = engine.solve(steps)
            require(plan["moved"], "No changes")
            return proposed, changes
        except ValueError as error:
            message = str(error)
            matches = [key for key in adjustable if message.startswith(engine.part+" / "+key+": Edge ")]
            if len(matches) != 1 or " length ratio " not in message:
                raise
            key = matches[0]
            if any(x["id"] == key for x in changes):
                raise
            index, step = indexed[key]
            default = engine.strength if step["kind"] in ("smooth", "arc_relax") else 1.
            original = number(step.get("strength", default), 1e-9, 1.)
            prefix = steps[:index+1]
            def fits(fraction):
                step["strength"] = original*fraction
                try:
                    engine.solve(prefix)
                    return True
                except ValueError as trouble:
                    if (not str(trouble).startswith(engine.part+" / "+key+": Edge ")
                            or " length ratio " not in str(trouble)):
                        raise
                    return False
            if not fits(minimum):
                raise ValueError(message+" (minimum still fails, revise anchors)") from error
            low, high = minimum, 1.
            for _ in range(7):
                mid = (low+high)*.5
                if fits(mid):
                    low = mid
                else:
                    high = mid
            step["strength"] = original*max(minimum, low*.995)
            changes.append(dict(id=key, original=original, suggested=step["strength"], cause=message))


def destination(path):
    resolved = path.resolve()
    require(resolved.suffix.lower()==".json" and not path.is_symlink() and ":" not in resolved.name,
            "Expected a new JSON file")
    for parent in resolved.parents:
        require(not (parent/"ledger.json").exists() and not parent.name.lower().startswith("studio-"),
                "Output must be outside session folders")
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--query-spec", type=Path)
    parser.add_argument("--steps", nargs="+", required=True)
    parser.add_argument("--minimum", type=float, default=.65)
    args = parser.parse_args()
    reply = json.loads(args.query.read_bytes())
    manifest = json.loads(args.manifest.read_bytes())
    cage = load_cage(reply, args.version, args.query_spec)
    proposal, changes = suggest(cage, manifest, args.steps, args.minimum)
    check_version(reply, args.version)
    report = dict(version=args.version, changes=changes, preview_required=True)
    if changes:
        payload = json.dumps(proposal, ensure_ascii=False, allow_nan=False, indent=2)
        with destination(args.output).open("x", encoding="utf8") as f:
            f.write(payload)
        report["manifest"] = str(args.output)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
