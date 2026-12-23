"""Reproducible source, skill and Blender extension packages. Standard library only."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.7.0"
ADDON = "tools/agent_sculpt_workflow_addon/"
SKILL = "skills/blender-agent-sculpt/"
DOCS = {"LICENSE", "NOTICE.md"}
LIST = "scripts/release-files.txt"


def source():
    allowed = (ROOT / LIST).read_text(encoding="utf-8").splitlines()
    if sorted(set(allowed)) != allowed or LIST not in allowed:
        raise ValueError("Invalid or unsorted distribution list")
    out = {}
    for name in allowed:
        path = ROOT / name
        if (not path.is_file() or path.resolve() != path or not path.is_relative_to(ROOT)
                or not re.fullmatch(r"[A-Za-z0-9_./-]+", name)
                or any(x in (".", "..", ".git") for x in name.split("/"))
                or path.relative_to(ROOT).as_posix() != name):
            raise ValueError("Unexpected source path: " + name)
        data = path.read_bytes()
        if b"\r" in data or b"\0" in data:
            raise ValueError("Use a clean checkout with LF text: " + name)
        data.decode("utf-8")
        out[name] = data
    manifest = out[ADDON + "blender_manifest.toml"].decode()
    if 'version = "0.7.0"' not in manifest or 'id = "agent_sculpt_workflow"' not in manifest:
        raise ValueError("Update extension release metadata first")
    return out


def write_package(dest, files):
    with ZipFile(dest, "x", compression=ZIP_DEFLATED) as bundle:
        for name, data in sorted(files.items()):
            member = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            bundle.writestr(member, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(dest) as bundle:
        if bundle.testzip() is not None or set(bundle.namelist()) != files.keys():
            raise ValueError("Bad archive: " + dest.name)
        for name, data in files.items():
            if bundle.read(name) != data:
                raise ValueError("Readback mismatch: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New, non-existent output directory")
    dest = parser.parse_args().directory
    files = source()
    docs = {name: files[name] for name in DOCS}
    packages = {
        f"agent_sculpt_workflow-{VERSION}.zip": {
            **docs, **{name[len(ADDON):]: b for name, b in files.items() if name.startswith(ADDON)}},
        f"blender-agent-sculpt-skill-{VERSION}.zip": {
            **docs, **{name: b for name, b in files.items() if name.startswith(SKILL)}},
        f"blender-agent-sculpt-{VERSION}.zip": {
            "blender-agent-sculpt/" + name: b for name, b in files.items()},
    }
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "SHA256SUMS.txt").open("x", encoding="utf-8", newline="\n") as out:
        for name, rows in sorted(packages.items()):
            path = dest / name
            write_package(path, rows)
            digest = sha256(path.read_bytes()).hexdigest()
            out.write(f"{digest}  {name}\n")
            print(name, len(rows), digest)


if __name__ == "__main__":
    main()
