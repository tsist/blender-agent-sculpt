"""Experimental depth-only fit. One read-only Blender sample, one proposal, no mesh edits."""
import argparse
import json
from pathlib import Path
import subprocess

from fit_strength import PROJECT, check_version, common, destination
from sculpt_paths import Paths
from seat_fit import fit_sheet


def put(path, value):
    body = json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2)
    with path.open("x", encoding="utf8") as output:
        output.write(body)


def plan_inputs(m, state, sheet, shell, reach):
    snap = m.query["snapshot"]
    mods = snap["modifiers"]
    common.need(state["object"] == snap["identity"]["name"] and snap["visible"]
                and not snap["identity"]["risks"], "Check object, display, and local users")
    common.need([mod["type"] for mod in mods] == ["SUBSURF", "MASK"]
                and all(mod["viewport"] for mod in mods), "Need visible subdivision then mask")
    common.need(sheet != shell and sheet in m.slots and shell in m.slots, "Identify both material slots")
    ids = m.ids(sheet)
    chosen = set(ids)
    common.need(not chosen.intersection(m.ids(shell))
                and all(m.adj[i] and m.adj[i] <= chosen for i in ids)
                and all(3 <= len(v) <= 512 for v in m.pieces(sheet)),
                "Pick only complete small independent components")
    common.need(all(slot == sheet or chosen.isdisjoint(face)
                    for _,slot,_,face in m.query["detail"]["faces"]), "Shared sheet vertices")
    return dict(source=state["good"], object=state["object"], axis=[0,-1,0], sheet=sheet, shell=shell,
                materials={str(i): m.materials[i] for i in (sheet, shell)}, ids=ids,
                mask=mods[-1]["name"], reach_mm=reach, control_sha256=snap["identity"]["hashes"]["position"])


def measure(out, params):
    script = Path(__file__).resolve().with_name("sample_sheet.py")
    spec = dict(script=common.desc(script), trust="execute_local_python_without_sandbox",
                params=params, outputs=["output-spacing.json"])
    request = out / "measure.json"
    put(request, spec)
    cmd = ["pwsh", "-NoProfile", "-File", str(PROJECT/"blenderctl.ps1"), "--jobs-dir", str(out/"jobs"),
           "--timeout", "100", "extension", "run", "--manifest", str(request)]
    p = subprocess.run(cmd, cwd=PROJECT, capture_output=True, timeout=125)
    with (out/"reply.json").open("xb") as report:
        report.write(p.stdout)
    if p.stderr:
        with (out/"stderr.log").open("xb") as err:
            err.write(p.stderr)
    common.need(not p.returncode, "Sample refused. Inspect " + str(out/"reply.json"))
    r = json.loads(p.stdout)
    data = r["data"]
    common.need(r["ok"] and data["script_sha256_observed"] == spec["script"]["expected_sha256"]
                and data["result"]["unchanged"], "Unverified sampler")
    row, = data["outputs"]
    path = Path(row["file"])
    common.need(path.name == "output-spacing.json" and path.resolve().is_relative_to(out/"jobs"),
                "Unexpected sample path")
    hits = common.read_json(path, expected_sha256=row["sha256"])
    for key in ("object", "source", "control_sha256", "ids", "axis", "sheet", "shell", "mask"):
        common.need(hits[key] == params[key], "Different sample: " + key)
    common.need(hits["hit"] == data["result"]["hit"] >= len(params["ids"])
                and hits["gap_mm"] == data["result"]["gap_mm"], "Inconsistent sample")
    return hits


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("query", type=Path, help="Full stable studio query receipt")
    cli.add_argument("out", type=Path, help="New directory outside all studio sessions")
    cli.add_argument("--sheet", type=int, required=True, help="Entire independent sheet material slot")
    cli.add_argument("--shell", type=int, required=True, help="Supporting surface material slot")
    cli.add_argument("--reach", type=float, default=6., help="Half length of -Y/+Y probes in mm")
    cli.add_argument("--gap", type=float, help="Proposed median control gap in mm. Omit to measure only")
    cli.add_argument("--budget", type=float, help="Maximum world displacement in mm")
    cli.add_argument("--stretch", type=float, help="Limit on an edge and its inverse")
    args = cli.parse_args()
    if not __debug__ or not 0 < args.reach < float("inf"):
        cli.error("Use enabled checks and a positive finite reach")
    if args.gap is not None:
        if not (0 < args.gap < args.reach and args.budget is not None and 0 < args.budget < float("inf")
                and args.stretch is not None and 1 < args.stretch <= 1.5):
            cli.error("Specify a positive gap within reach, a budget and a stretch limit in (1, 1.5]")
    elif args.budget is not None or args.stretch is not None:
        cli.error("Specify --gap for an edit proposal")
    reply = json.loads(args.query.read_bytes())
    version = reply["input_version"]
    mesh = Paths.load(args.query)
    folder = check_version(reply, version)
    common.need(common.state(folder)["object"] == reply["current"]["object"]
                and mesh.query["input_version"] == version, "Changed target")
    params = plan_inputs(mesh, reply["current"], args.sheet, args.shell, args.reach)
    out = destination(args.out/"preview.json").parent
    out.mkdir()
    hits = measure(out, params)
    result = dict(version=version, measured_mm=hits["gap_mm"], samples=hits["hit"])
    if args.gap is not None:
        def field(key):
            return {int(i):v for i,v in hits[key].items()}
        support = [i for i,slot,_,_ in mesh.query["detail"]["faces"] if slot == args.shell]
        step, stats = fit_sheet(mesh, params["ids"], support, axis=params["axis"], gap_mm=args.gap,
                                sheet_mm=field("sheet_mm"), support_mm=field("support_mm"))
        common.need(0 < max(abs(v[1]) for _,v in step["deltas"]) <= args.budget, "Zero move or beyond budget")
        common.need(all(part["ratio"][0] >= 1/args.stretch and part["ratio"][2] <= args.stretch
                        for part in stats["parts"]), "Adjust the target. Edge ratio out of range")
        config = dict(part="eye", allow="sheet", regions=dict(sheet=dict(ids=params["ids"])),
                      max_mm=args.budget, max_stretch=args.stretch)
        proposal = dict(config=config, steps=[step], observe_mask=params["mask"])
        put(out/"estimate.json", stats)
        result.update(proposed_mm=stats["predicted_mm"], plan=str(out/"preview.json"), preview_required=True)
    check_version(reply, version)
    common.need(json.loads(args.query.read_bytes()) == reply, "Changed query receipt")
    if args.gap is not None:
        put(out/"preview.json", proposal)
    put(out/"summary.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
