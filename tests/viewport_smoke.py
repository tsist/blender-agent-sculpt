"""Run the public sculpt viewport CLI against a generated paired-dome mesh.

No external assets required. Verifies isolated viewport open, rigid-follow
landmarks, boolean group exclusion, midline clearance guard, multi-mode smooth,
online audit, raw-cage inspection auto-restore, independent cold reopen, and
clean session shutdown.

Use python -B tests/viewport_smoke.py NEW_DIRECTORY with BLENDER_EXE set.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]

FIXTURE_CODE = r"""
import bpy, math, sys
from pathlib import Path

dest = Path(sys.argv[sys.argv.index('--') + 1])
bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
scene.unit_settings.scale_length = 1.0

mesh = bpy.data.meshes.new('BodyCage')
obj = bpy.data.objects.new('BodyCage', mesh)
scene.collection.objects.link(obj)

nx, nz = 29, 21
xs = [-0.28 + 0.56 * i / (nx - 1) for i in range(nx)]
zs = [0.92 + 0.44 * j / (nz - 1) for j in range(nz)]

verts, landmark_l, landmark_r, torso, front, arm_l, arm_r = [], [], [], [], [], [], []
for z in zs:
    for x in xs:
        ax = abs(x)
        y = -0.06 * math.cos(min(ax / 0.28, 1.0) * math.pi * 0.5)
        r2 = (ax - 0.095) ** 2 + (z - 1.16) ** 2
        y -= 0.048 * math.exp(-r2 / (0.062 ** 2))
        lr = math.hypot(ax - 0.10, z - 1.15)
        idx = len(verts)
        if lr < 0.024:
            y -= 0.012 * (1.0 - (lr / 0.024) ** 2)
            (landmark_l if x > 0 else landmark_r).append(idx)
        verts.append((x, y, z))
        torso.append(idx)
        if ax <= 0.23 and 0.96 <= z <= 1.34:
            front.append(idx)
        if x >= 0.21:
            arm_l.append(idx)
        if x <= -0.21:
            arm_r.append(idx)

faces = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i)
         for j in range(nz - 1) for i in range(nx - 1)]
mesh.from_pydata(verts, [], faces)
mesh.update()
for p in mesh.polygons:
    p.use_smooth = True

for name, ids in (('Torso', torso), ('Front', front), ('Arm.L', arm_l),
                  ('Arm.R', arm_r), ('Landmark.L', landmark_l), ('Landmark.R', landmark_r)):
    vg = obj.vertex_groups.new(name=name)
    vg.add(ids, 1.0, 'REPLACE')

sub = obj.modifiers.new('Subsurf', 'SUBSURF')
sub.levels = 2
sub.render_levels = 2
bpy.ops.wm.save_as_mainfile(filepath=str(dest))
"""

VERIFY_CODE = r"""
import bpy, json, sys
import numpy as np
from pathlib import Path

src_path = Path(sys.argv[sys.argv.index('--') + 1])
cand_path = Path(sys.argv[sys.argv.index('--') + 2])
out_json = Path(sys.argv[sys.argv.index('--') + 3])

def load_data(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    obj = bpy.data.objects['BodyCage']
    m = obj.data
    n = len(m.vertices)
    base = np.empty(n * 3, np.float32)
    cur = np.empty(n * 3, np.float32)
    if m.shape_keys and 'DemoSculpt' in m.shape_keys.key_blocks:
        m.shape_keys.reference_key.data.foreach_get('co', base)
        m.shape_keys.key_blocks['DemoSculpt'].data.foreach_get('co', cur)
    else:
        m.vertices.foreach_get('co', base)
        cur[:] = base
    base = base.reshape(n, 3).astype(np.float64)
    cur = cur.reshape(n, 3).astype(np.float64)
    groups = {g.name: [v.index for v in m.vertices if any(vg.group == g.index and vg.weight >= 0.5 for vg in v.groups)]
              for g in obj.vertex_groups}
    sub_on = [bool(mod.show_viewport) for mod in obj.modifiers if mod.type == 'SUBSURF']
    return base, cur, groups, sub_on

b0, _, groups, _ = load_data(src_path)
b1, c1, _, sub_on = load_data(cand_path)
ll, lr = np.array(groups['Landmark.L']), np.array(groups['Landmark.R'])
arms = np.array(sorted(set(groups['Arm.L']) | set(groups['Arm.R'])))

def max_pair_err_mm(ids):
    d0 = np.linalg.norm(b0[ids][:, None, :] - b0[ids][None, :, :], axis=-1)
    d1 = np.linalg.norm(c1[ids][:, None, :] - c1[ids][None, :, :], axis=-1)
    return float(np.max(np.abs(d1 - d0)) * 1000.0)

moved = np.linalg.norm(c1 - b0, axis=1) > 1e-6
pos_m = moved & (b0[:, 0] > 1e-5)
neg_m = moved & (b0[:, 0] < -1e-5)
crossings = int(((b0[:, 0] > 1e-5) & (c1[:, 0] < -1e-5)).sum() + ((b0[:, 0] < -1e-5) & (c1[:, 0] > 1e-5)).sum())
report = dict(
    sub_on=sub_on,
    basis_diff_mm=round(float(np.max(np.linalg.norm(b1 - b0, axis=1)) * 1000.0), 6),
    landmark_l_err_mm=round(max_pair_err_mm(ll), 6),
    landmark_r_err_mm=round(max_pair_err_mm(lr), 6),
    landmark_l_shift_mm=round(float(np.linalg.norm(c1[ll].mean(0) - b0[ll].mean(0)) * 1000.0), 4),
    landmark_r_shift_mm=round(float(np.linalg.norm(c1[lr].mean(0) - b0[lr].mean(0)) * 1000.0), 4),
    arm_max_mm=round(float(np.max(np.linalg.norm(c1[arms] - b0[arms], axis=1)) * 1000.0), 6),
    midline_crossings=crossings,
    min_pos_x_m=round(float(c1[pos_m, 0].min()) if pos_m.any() else 0.0, 6),
    max_neg_x_m=round(float(c1[neg_m, 0].max()) if neg_m.any() else 0.0, 6),
)
out_json.write_text(json.dumps(report, indent=2), encoding='utf-8')
"""


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def run_cli(jobs_dir: Path, action: str, *, session=None, manifest=None, params=None, discard=False):
    cmd = ["pwsh", "-NoProfile", "-File", "blenderctl.ps1",
           "--jobs-dir", str(jobs_dir), "--compact", "sculpt", "viewport", action]
    if session:
        cmd.extend(["--session", session])
    if manifest:
        cmd.extend(["--manifest", str(manifest)])
    if params is not None:
        cmd.extend(["--params", json.dumps(params, ensure_ascii=False)])
    if discard:
        cmd.append("--discard")
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=240)
    check(bool(proc.stdout.strip()), f"{action} empty stdout (rc={proc.returncode}): {proc.stderr}")
    reply = json.loads(proc.stdout)
    check(proc.returncode == 0 and reply.get("ok"), f"{action} failed: {reply} | {proc.stderr}")
    return reply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="A new output directory")
    out = parser.parse_args().directory.resolve()
    blender = Path(os.environ.get("BLENDER_EXE", ""))
    if not blender.is_absolute() or not blender.is_file():
        parser.error("Set BLENDER_EXE to an absolute path to blender.exe")
    out.mkdir(parents=True, exist_ok=False)
    jobs = out / "jobs"
    jobs.mkdir()

    src = out / "dome.blend"
    fix_py = out / "make_dome.py"
    fix_py.write_text(FIXTURE_CODE, encoding="utf-8")
    subprocess.run([str(blender), "--background", "--factory-startup", "--disable-autoexec",
                    "--offline-mode", "--python-exit-code", "23", "--python", str(fix_py),
                    "--", str(src)], cwd=out, check=True, timeout=120)
    src_sha = sha(src)

    open_manifest = out / "open.json"
    open_manifest.write_text(json.dumps({
        "source": {"file": str(src), "expected_sha256": src_sha},
        "object": "BodyCage",
        "layer_name": "DemoSculpt",
        "rigid_groups": ["Landmark.*"],
        "rigid_blend": 2,
        "camera": {"angle": "front45", "focus": [0.0, -0.05, 1.15], "distance": 0.42},
    }, indent=2), encoding="utf-8")

    opened = run_cli(jobs, "open", manifest=open_manifest)
    sid = opened["session"]
    check(opened.get("rigid_verts") == 12 and Path(opened["view"]).is_file(), f"Bad open: {opened}")
    try:
        r_view = run_cli(jobs, "view", session=sid, params={"mode": "rigid"})
        check(Path(r_view["view"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), "Bad rigid PNG")
        run_cli(jobs, "select", session=sid, params={
            "groups": ["Torso"], "require_groups": ["Front"],
            "exclude_groups": ["Arm.L", "Arm.R"], "mirror_x": True,
        })
        run_cli(jobs, "brush", session=sid, params={
            "kind": "scale", "factors": [1.35, 1.45, 1.35],
            "side_center": True, "midline_clearance": 0.005, "rigid_blend": 2,
        })
        run_cli(jobs, "adjust", session=sid, params={"rigid_follow": False, "no_shot": True})
        run_cli(jobs, "adjust", session=sid, params={"rigid_follow": True, "rigid_blend": 2, "no_shot": True})
        run_cli(jobs, "accept", session=sid, params={"no_shot": True})
        run_cli(jobs, "brush", session=sid, params={
            "kind": "smooth", "mode": "delta_diffuse", "iterations": 4,
            "lam": 0.35, "preserve_volume": True, "midline_clearance": 0.005, "no_shot": True,
        })
        run_cli(jobs, "accept", session=sid, params={"no_shot": True})
        run_cli(jobs, "undo", session=sid, params={"no_shot": True})
        run_cli(jobs, "redo", session=sid, params={"no_shot": True})
        aud = run_cli(jobs, "audit", session=sid, params={})
        check(aud["cage_midline_crossings"]["total"] == 0
              and aud["eval_midline_crossings"]["total"] == 0
              and aud["symmetry"]["max_mm"] < 0.02, f"Bad audit: {aud}")
        run_cli(jobs, "view", session=sid, params={"mode": "solid", "subsurf": False, "shade_flat": True, "no_shot": True})
        saved = run_cli(jobs, "save", session=sid, params={})
        check(saved["cold_open"] is True and saved["source_protected"] is True, f"Bad save: {saved}")
        cand = Path(saved["candidate"]["file"])
    finally:
        closed = run_cli(jobs, "close", session=sid, discard=False)
        check(closed.get("state") == "stopped", f"Session did not stop: {closed}")

    check(sha(src) == src_sha, "Source file changed")
    ver_py = out / "verify_dome.py"
    ver_py.write_text(VERIFY_CODE, encoding="utf-8")
    metrics_path = out / "metrics.json"
    subprocess.run([str(blender), "--background", "--factory-startup", "--disable-autoexec",
                    "--offline-mode", "--python-exit-code", "23", "--python", str(ver_py),
                    "--", str(src), str(cand), str(metrics_path)], cwd=out, check=True, timeout=120)
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    check(m["sub_on"] == [True] and m["basis_diff_mm"] == 0.0
          and m["landmark_l_err_mm"] < 0.005 and m["landmark_r_err_mm"] < 0.005
          and m["landmark_l_shift_mm"] > 5.0 and m["landmark_r_shift_mm"] > 5.0
          and m["arm_max_mm"] == 0.0 and m["midline_crossings"] == 0
          and m["min_pos_x_m"] >= 0.005 - 1e-5 and m["max_neg_x_m"] <= -0.005 + 1e-5,
          f"Metrics check failed: {m}")
    print(f"PASS: viewport smoke verified ({m}). Evidence in {out}")


if __name__ == "__main__":
    main()
