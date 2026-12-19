"""Guarded Linux batch smoke, using the product's public CLI and synthetic grid."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from smoke import CONFIG, DELTA, MOVED, ORIGINAL, ROOT, report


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
        return report(result["data"]["report"])["result"]

    result = batch("query", dict(base, mode="query", query={"regions": CONFIG["regions"]}))
    assert not result["blocked"] and result["snapshot"]["identity"]["hashes"]["position"] == ORIGINAL
    control = dict(id="lift", kind="grab", seeds=[4], radius_mm=0, delta_mm=DELTA)
    recipe = dict(CONFIG, controls=[control], target=result["target"])
    preview = batch("preview", dict(base, mode="preview", recipe=recipe))
    assert preview["ready"] and preview["coverage"]["moved"] == [4], preview
    assert preview["geometry_sha256"] == MOVED
    before = set(jobs.iterdir())
    batch("apply", dict(base, mode="apply", recipe=recipe, signature=preview["signature"]),
          error="UNSUPPORTED")
    assert set(jobs.iterdir()) == before, "Unsupported mode must not create a job"
    bad = dict(base, mode="query", source=dict(base["source"], expected_sha256="0" * 64))
    batch("wrong-sha", bad, error="CONFLICT")
    assert not list(jobs.rglob("*.blend"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
    print("PASS: guarded Linux query and 0.5 mm preview; rejected apply and wrong SHA")


if __name__ == "__main__":
    main()
