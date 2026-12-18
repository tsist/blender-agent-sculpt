"""Run the public CLI against a generated 3x3 grid. No external assets required.

Use python -B tests/smoke.py NEW_DIRECTORY with BLENDER_EXE set to an absolute
executable path. Keep the resulting manifests, receipts and jobs together.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

from grid_fixture import grid


ROOT = Path(__file__).resolve().parents[1]
CONFIG = dict(regions={"centre": {"ids": [4]}}, allow="centre", max_mm=1.0)
DELTA = [0, 0, 0.5]


def positions(height):
    # Blender stores vertex positions as consecutive little-endian float32 XYZs.
    return hashlib.sha256(b"".join(struct.pack("<3f", *p) for p in grid(height))).hexdigest()


ORIGINAL = positions(0)
MOVED = positions(DELTA[2] / 1000)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_file(descriptor):
    path = Path(descriptor["file"])
    check(sha(path) == descriptor["expected_sha256"], f"Fingerprint mismatch: {path}")
    return path


def report(descriptor):
    return json.loads(verified_file(descriptor).read_bytes())


def verify_save(result, expected):
    check(result["cold_open"], "Missing independent reopen")
    candidate = verified_file(result["candidate"])
    cold = report(result.get("cold_report") or result["cold"])
    before = json.loads((candidate.parent / "batch-preflight.json").read_bytes())
    check(cold["ok"] and cold["pid"] != before["pid"], "Expected another Blender process")
    check(cold["sha256"] == before["sha256"] == result["candidate"]["expected_sha256"],
          "Saved file differs from the verified candidate")
    check(cold["control_sha256"] == expected and not cold["protected_changes"],
          "Unexpected control coordinates or protected changes")
    check(cold["evaluated"] == before["evaluated"], "Evaluated surface changed on reopen")


def run(out, source):
    base = dict(source=source, object="Grid")
    jobs = out / "jobs"
    jobs.mkdir()

    def cli(label, *args, body=None, reject=False):
        print(label, flush=True)
        cmd = ["pwsh", "-NoProfile", "-File", "blenderctl.ps1",
               "--jobs-dir", str(jobs), "sculpt", *args]
        if body is not None:
            path = out / f"{label}.json"
            path.write_text(json.dumps(body, indent=2), encoding="utf-8")
            cmd.extend(["--manifest", str(path)])
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=540)
        (out / f"{label}.receipt.json").write_bytes(proc.stdout)
        if proc.stderr:
            (out / f"{label}.stderr.log").write_bytes(proc.stderr)
        try:
            reply = json.loads(proc.stdout)
        except ValueError as exc:
            raise RuntimeError(f"Invalid CLI output for {label} in {out}") from exc
        if reject:
            check(proc.returncode != 0 and reply["ok"] is False
                  and "Preview signature mismatch" in str(reply["error"]),
                  f"Expected a signature rejection, got {reply}")
        else:
            check(proc.returncode == 0 and reply["ok"], f"{label} failed: {reply}")
        return reply

    snap = cli("snapshot", "snapshot", body=base)
    identity = report(snap["data"]["report"])["target"]["identity"]
    check(identity["vertices"] == 9 and identity["hashes"]["position"] == ORIGINAL,
          "Snapshot does not match the source grid")

    def batch(mode, **kwargs):
        reply = cli(mode, "batch", body=dict(base, mode=mode, **kwargs))
        data = reply["data"]
        return data["report"], report(data["report"])["result"]

    _, query = batch("query", query={"regions": CONFIG["regions"]})
    check(not query["blocked"] and query["snapshot"]["identity"] == identity,
          "Grid is blocked or snapshot changed")
    control = dict(id="lift", kind="grab", seeds=[4], radius_mm=0, delta_mm=DELTA)
    recipe = dict(CONFIG, controls=[control], target=query["target"])
    _, preview = batch("preview", recipe=recipe)
    check(preview["ready"] and preview["coverage"]["moved"] == [4]
          and preview["geometry_sha256"] == MOVED, f"Unexpected preview: {preview['reasons']}")
    signature = preview["signature"]
    wrong = ("0" if signature[0] != "0" else "1") + signature[1:]
    cli("bad-signature", "batch", reject=True,
        body=dict(base, mode="apply", recipe=recipe, signature=wrong))
    check(not any(jobs.rglob("*.blend")), "Read-only or rejected operation saved a file")
    history, applied = batch("apply", recipe=recipe, signature=signature)
    verify_save(applied, MOVED)
    for mode, expected in (("replay", MOVED), ("undo", ORIGINAL)):
        _, result = batch(mode, history=history)
        verify_save(result, expected)

    def studio(action, *args, body=None):
        return cli("studio-" + action, "studio", action, "--session", "grid",
                   "--id", action, *args, body=body)

    opened = studio("open", body=base)
    try:
        version = opened["current"]["version"]
        step = dict(id="lift", kind="exact", deltas=[[4, DELTA]])
        draft = studio("preview", "--version", version, body=dict(config=CONFIG, steps=[step]))
        check(draft["ready"] and report(draft["report"])["geometry_sha256"] == MOVED,
              "Studio and batch previews disagree")
        studio("commit", "--version", version, "--signature", draft["signature"])
        done = studio("wait")["last_commit"]
        check(done["ok"] and done["id"] == "commit", "Missing accepted commit")
        verify_save(done, MOVED)
    finally:
        closed = studio("close")
        check(not closed["current"]["host"], "Studio owner did not stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="A new output directory")
    out = parser.parse_args().directory.resolve()
    blender = Path(os.environ.get("BLENDER_EXE", ""))
    if not blender.is_absolute() or not blender.is_file():
        parser.error("Set BLENDER_EXE to an absolute path to blender.exe")
    out.mkdir(parents=True, exist_ok=False)
    path = out / "grid.blend"
    fixture = Path(__file__).resolve().with_name("grid_fixture.py")
    subprocess.run([str(blender), "--background", "--factory-startup", "--disable-autoexec",
                    "--offline-mode", "--python-exit-code", "23", "--python", str(fixture),
                    "--", str(path)], cwd=out, check=True, timeout=120)
    source = dict(file=str(path), expected_sha256=sha(path))
    try:
        run(out, source)
    finally:
        verified_file(source)
    print(f"PASS: grid lifted 0.5 mm and restored. Evidence in {out}")


if __name__ == "__main__":
    main()
