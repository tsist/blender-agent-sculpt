# Blender Agent Sculpt

Edit character and organic control cages inside an isolated live Blender 5.3.0 viewport, storing every edit in a reversible relative shape key while keeping the original file untouched. Supports scale-preserving rigid-follow protection for fine landmarks, boolean vertex-group/face-set exclusions, all-brush midline anti-crossing barriers with configurable clearance, 6-mode smoothing, non-destructive view hiding, online geometry audits, and independent cold-reopen verification.

**v0.7.0** · Windows x64 · Blender 5.3.0 build `02f0899d78e3` · PowerShell 7 · [GPL-3.0-or-later](LICENSE) · [中文](README.md)

[Download release](https://github.com/tsist/blender-agent-sculpt/releases/tag/v0.7.0) · [Agent skill](skills/blender-agent-sculpt/SKILL.md) · [Validation](docs/VALIDATION.md) · [Changelog](CHANGELOG.md)

## Quick start

Extract `blender-agent-sculpt-0.7.0.zip` or clone this repository. Open PowerShell 7 at the repository root and point `BLENDER_EXE` to a trusted local Blender 5.3.0 build (`02f0899d78e3`):

```powershell
$env:BLENDER_EXE = (Resolve-Path -LiteralPath (Read-Host 'Full path to blender.exe')).Path
$env:BLENDER_AGENT_SCULPT_ROOT = $PWD.Path
$python = Join-Path (Split-Path $env:BLENDER_EXE) '5.3/python/bin/python.exe'
./blenderctl.ps1 discover --product sculpt --actions
./blenderctl.ps1 sculpt viewport --help

# Live isolated-viewport smoke test (rigid-follow landmarks, group exclusion, midline guard, audit, cold reopen)
$vpSample = Join-Path $env:TEMP ('sculpt-vp-' + [guid]::NewGuid().ToString('N'))
& $python -B tests/viewport_smoke.py $vpSample

# Batch + Studio smoke test (9-vertex grid lift, bad signature rejection, replay/undo, resident commit)
$batchSample = Join-Path $env:TEMP ('sculpt-batch-' + [guid]::NewGuid().ToString('N'))
& $python -B tests/smoke.py $batchSample
```

## Interfaces & Highlights (v0.7.0)

- **[Viewport Sculpt 0.7.0](skills/blender-agent-sculpt/references/viewport.md) (Default)**: Isolated live-desktop Blender viewport (`./blenderctl.ps1 sculpt viewport ...`) sharing the exact same engine as the 3D Viewport sidebar panel (**雕刻编辑 → 多尺度雕刻**).
  - **Rigid-Follow Landmarks (`rigid`)**: Mark fine anatomical details or detached islands (via selection, vertex group wildcards, face sets, or spherical radius) so macro `scale / grab / inflate / smooth / twist` translates and locally rotates them rigidly via boundary Kabsch alignment without scaling or flattening them, with C2 quintic ring blending into surrounding geometry.
  - **Boolean Selection Filters**: `require_groups` intersection, `exclude_groups` / `exclude_face_sets` / `exclude_materials` (enforced across `mirror_x` and `grow`), plus `stop_crease` in `smart` flood mode.
  - **All-Brush Midline Barrier**: Automatic X=0 seam lock and anti-crossing wall across all 5 brushes under `mirror_x`, plus configurable `midline_clearance` and `guard_midline` for single-sided edits.
  - **6-Mode Smooth & Online Audit**: `uniform`, `taubin`, `tangential`, `delta_diffuse`, `inverse_length`, and `cotangent` with `preserve_volume` and `symmetrize`; non-destructive `view_hide`, raw-cage inspection (`subsurf: false`, `shade_flat: true`), read-only `audit`, `protect_keys` layer locking, and independent cold-reopen `save`.
- **[Batch 0.2.1](skills/blender-agent-sculpt/references/batch.md)**: Deterministic signed preview/apply/replay/undo on static unrigged control cages, now with default local X symmetry and detached-layer crossing guards.
- **[Studio 0.5.2](skills/blender-agent-sculpt/references/studio.md) (Experimental)**: Resident isolated worker for ordered edge-flow alignment, relaxation, contour smoothing, and local recomputation.
- **[Read-only Image Pinpointing (`sculpt pinpoint`)](skills/blender-agent-sculpt/references/view-mark.md)**: Map user-marked reference or chat screenshots back to mesh faces with echo overlays, occlusion records, and read-only region previews (`view-mark/1`).
- **[Legacy Handoff Panel 0.1.0](skills/blender-agent-sculpt/references/live.md)**: Preserved as a collapsed sub-panel inside `agent_sculpt_workflow-0.7.0.zip`.
- **[Agent Skill](skills/blender-agent-sculpt/SKILL.md)**: Copy `skills/blender-agent-sculpt` into your agent skill directory alongside the full toolkit.

## Test and build

Run from a clean checkout using Blender's bundled Python (or Python 3.11+ with NumPy):

```powershell
& $python -B -m unittest discover -s tests
& $python -B scripts/build_release.py dist
& $env:BLENDER_EXE --background --factory-startup --command extension validate ./dist/agent_sculpt_workflow-0.7.0.zip
```

See [validation notes](docs/VALIDATION.md), [release notes](CHANGELOG.md), and [licensing](NOTICE.md).
