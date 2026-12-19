"""Guarded Linux batch query, preview and apply smoke, using the product's public CLI and synthetic grid."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from smoke import CONFIG, DELTA, MOVED, ORIGINAL, ROOT, report, verify_save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory.resolve()
    out.mkdir(parents=True)
    source = out / "grid.blend"
    jobs = out / "jobs"
    executable = os.environ["BLENDER_EXE"]
    subprocess.run([executable, "--background", "--factory-startup", "--disable-autoexec",
                    "--offline-mode", "--python-exit-code", "23", "--python",
                    str(Path(__file__).with_name("grid_fixture.py")), "--", str(source)],
                   cwd=out, check=True, timeout=120)
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    base = dict(object="Grid", source=dict(file=str(source), expected_sha256=expected))
    cli = [sys.executable, "-B", str(ROOT / "tools/blenderctl/cli.py"), "--jobs-dir", str(jobs)]

    def batch(name, manifest, error=None):
        path = out / (name + ".json")
        path.write_text(json.dumps(manifest), encoding="utf-8")
        p = subprocess.run([*cli, "sculpt", "batch", "--manifest", str(path)], cwd=ROOT,
                           capture_output=True, timeout=120)
        (out / (name + ".receipt.json")).write_bytes(p.stdout)
        result = json.loads(p.stdout)
        if error:
            assert p.returncode != 0 and result["error"]["code"] == error, result
            return
        assert p.returncode == 0 and result["ok"], result
        return result["data"]

    data = batch("query", dict(base, mode="query", query={"regions": CONFIG["regions"]}))
    result = report(data["report"])["result"]
    assert not result["blocked"] and result["snapshot"]["identity"]["hashes"]["position"] == ORIGINAL
    control = dict(id="lift", kind="grab", seeds=[4], radius_mm=0, delta_mm=DELTA)
    recipe = dict(CONFIG, controls=[control], target=result["target"])
    data = batch("preview", dict(base, mode="preview", recipe=recipe))
    preview = report(data["report"])["result"]
    assert preview["ready"] and preview["coverage"]["moved"] == [4], preview
    assert preview["geometry_sha256"] == MOVED
    signature = preview["signature"]
    wrong = ("0" if signature[0] != "0" else "1") + signature[1:]
    batch("wrong-signature", dict(base, mode="apply", recipe=recipe, signature=wrong),
          error="VALIDATION_FAILED")
    bad = dict(base, mode="query", source=dict(base["source"], expected_sha256="0" * 64))
    batch("wrong-sha", bad, error="CONFLICT")
    assert not list(jobs.rglob("*.blend")), "A read-only or rejected request saved a Blender file"

    applied = batch("apply", dict(base, mode="apply", recipe=recipe, signature=signature))
    verify_save(applied, MOVED)
    candidate = Path(applied["candidate"]["file"])
    assert candidate != source
    assert hashlib.sha256(candidate.read_bytes()).hexdigest() == applied["candidate"]["expected_sha256"]
    probe = ("import bpy,hashlib,struct; "
             "o=bpy.data.objects['Grid']; "
             "h=hashlib.sha256(b''.join(struct.pack('<3f', *v.co) for v in o.data.vertices)); "
             f"assert h.hexdigest() == {MOVED!r}")
    subprocess.run([executable, "--background", "--factory-startup", "--disable-autoexec",
                    "--offline-mode", "--python-exit-code", "23", str(candidate),
                    "--python-expr", probe],
                   check=True, timeout=120)
    replay = batch("replay", dict(base, mode="replay", history=applied["report"]))
    verify_save(replay, MOVED)
    undone = batch("undo", dict(base, mode="undo", history=applied["report"]))
    verify_save(undone, ORIGINAL)
    assert len({applied["candidate"]["file"], replay["candidate"]["file"], undone["candidate"]["file"]}) == 3
    bad_history = dict(applied["report"], expected_sha256="0" * 64)
    old_candidates = set(jobs.rglob("batch-candidate.blend"))
    batch("wrong-history", dict(base, mode="replay", history=bad_history), error="CONFLICT")
    assert set(jobs.rglob("batch-candidate.blend")) == old_candidates
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
    print("PASS: Linux query, preview, apply, replay, undo, protected source and published candidate reopen")


if __name__ == "__main__":
    main()
