"""Regression tests on grid_fixture.py and a real 512 px top view.

Use only with the synthetic fixture and board in references/view-mark.md.
The test repeats deterministic grid positions. For actual tasks review each
echo and all affected objects before sending a second request.
"""
import argparse
import json
from pathlib import Path
import subprocess

from smoke import ROOT, check, report, sha, verified_file


def ref(path):
    return dict(file=str(path), expected_sha256=sha(path))


def run(folder, out):
    source = ref(folder / "grid.blend")
    view = dict(report=ref(folder / "grid-top.json"), image=ref(folder / "grid-top.png"), tile=0)
    jobs = out / "jobs"
    jobs.mkdir(parents=True, exist_ok=False)

    def cli(label, body, action="pinpoint"):
        path = out / (label + ".json")
        path.write_text(json.dumps(body, indent=2), encoding="utf-8")
        p = subprocess.run(["pwsh", "-NoProfile", "-File", "blenderctl.ps1", "--jobs-dir", str(jobs),
                            "sculpt", action, "--manifest", str(path)], cwd=ROOT, capture_output=True, timeout=360)
        (out / (label + ".receipt.json")).write_bytes(p.stdout)
        check(p.returncode == 0, f"{label}: {p.stdout!r} {p.stderr!r}")
        reply = json.loads(p.stdout)
        check(reply["ok"], label)
        data = reply["data"]
        record = report(data["report"])
        if action == "pinpoint":
            check(data["edit_authorized"] is False and record["request"] == body, label)
            check(("preview" in record) == (data["stage"] == "selection_preview"), label)
            for key in ("echo_image", "selection_image"):
                if key in data:
                    print(label, key, verified_file(data[key]), flush=True)
        return record

    base = dict(source=source, view=view, coordinates="original", object="Grid")
    point = dict(base, scope="point", intent="Top left square", point=[160, 220], receiver="sculpt",
                 region=dict(fixed=[0], limit=list(range(1, 9)), falloff_mm=12), protect=dict(max_mm=0.5))
    probe = cli("point", point)
    check(probe["status"]["stage"] == "located" and probe["status"]["reasons"] == ["inspect_echo_first"]
          and probe["hits"]["hits"][0]["source_face"] == 2 and probe["measurement"] is None, "Wrong face")
    reviewed = dict(point, review_sha256=probe["status"]["review_sha256"])
    stale = cli("changed", dict(reviewed, point=[180, 220]))
    check(stale["status"]["reasons"] == ["review_changed"] and "preview" not in stale, "Stale review")
    disabled = cli("holdout", dict(reviewed, purpose="holdout"))
    check(disabled["measurement"] is None and disabled["status"]["stage"] == "annotation", "Holdout leak")
    missed = cli("background", dict(point, point=[20, 220]))
    check("miss" in missed["status"]["reasons"] and "preview" not in missed, "Unexpected snapping")
    selected = cli("sculpt", reviewed)["preview"]
    check(selected["core"] == selected["seeds"] == [3, 4, 6, 7] and selected["fixed"] == [0]
          and selected["falloff"] == [1, 5, 8] and selected["affected"]["data_users"] == ["Grid"],
          "Unexpected control region")
    verified_file(selected["page"])
    report(selected["snapshot"])
    location = report(selected["receipt"])
    recipe = {k: location[k] for k in ("object", "source", "snapshot", "intent", "selection", "protect")}
    check(cli("independent", recipe, "locate")["result"] == location["result"], "Different locate result")

    # Draw from right to left to check unsorted pick history across the central edge.
    area = dict(base, scope="area", intent="Both top faces", receiver="hard_surface",
                polygon=[[268, 220], [256, 220], [256, 228], [268, 228]])
    hard = cli("faces", area)
    result = cli("face-preview", dict(area, review_sha256=hard["status"]["review_sha256"]))["preview"]
    region = report(result["receipt"])
    check(region["indices"] == [2, 3] and region["selection_history"] == result["allowed_faces"] == [3, 2]
          and region["region_sha256"] == result["region_sha256"], "Wrong face order")
    check(not any(jobs.rglob("*.blend")), "Unexpected edit")
    for item in (source, view["image"], view["report"]):
        verified_file(item)
    print("PASS: read-only view-mark and both grid selections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="Directory containing grid.blend and grid-top.png/json")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    run(args.fixture.resolve(), dest)
