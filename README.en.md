# Blender Agent Sculpt

Edit a local mesh within named regions and keep the original file intact. The default route previews an edit, binds the result to the source, recipe and code, then writes a separate candidate. A second Blender process reopens that file before it can be accepted.

**v0.2.0** · Windows x64 · Blender 5.3.0 build `02f0899d78e3` · PowerShell 7 · [GPL-3.0-or-later](LICENSE) · [中文](README.md)

[Get the release](https://github.com/tsist/blender-agent-sculpt/releases/tag/v0.2.0). The panel, agent instructions and reference recipes are primarily in Simplified Chinese. The command line uses JSON manifests and English operation names.

**New on main** · [View-mark walkthrough](skills/blender-agent-sculpt/references/view-mark.md) (Chinese). Use this checkout for `./blenderctl.ps1 sculpt pinpoint --manifest <file.json>` and the companion [blenderctl](https://github.com/tsist/blenderctl) for `preview` with PNG hash and projection record v1. Inspect the echo before requesting a read-only sculpt region or control face preview. Regenerate receipts in the same checkout. This command is absent from the v0.2.0 downloads.

## Quick start

Extract `blender-agent-sculpt-0.2.0.zip` or clone this repository. Open PowerShell 7 in the folder containing `blenderctl.ps1`. Select a trusted local installation with its bundled Python. The commands below use process-local environment variables.

```powershell
$env:BLENDER_EXE = (Resolve-Path -LiteralPath (Read-Host 'Full path to blender.exe')).Path
$env:BLENDER_AGENT_SCULPT_ROOT = $PWD.Path
$python = Join-Path (Split-Path $env:BLENDER_EXE) '5.3/python/bin/python.exe'
./blenderctl.ps1 discover --product sculpt --actions
$sample = Join-Path $env:TEMP ('sculpt-' + [guid]::NewGuid().ToString('N'))
& $python -B tests/smoke.py $sample
```

The [smoke test](tests/smoke.py) creates a nine-vertex mesh, lifts only its centre vertex by 0.5 mm, checks rejection of a bad preview signature, verifies replay and undo, and runs a complete resident commit. Keep the test directory to inspect the manifests, reports, `grid.blend` and the independently reopened candidates.

## Interfaces

- [Batch 0.2.0](skills/blender-agent-sculpt/references/batch.md) is the default. Run `./blenderctl.ps1 sculpt batch --manifest <file.json>` with `query`, `preview`, `apply`, `replay` or `undo`. Controls in one recipe share the same initial geometry.
- [Studio 0.5.1](skills/blender-agent-sculpt/references/studio.md) is experimental. Keep an isolated worker open for ordered steps, edge relaxation, contour smoothing and local recomputation. Check `receipt` and `status` before retrying an interrupted request. After a commit, use `wait` and confirm the accepted file before handoff. Close the session when finished.
- [Panel 0.1.0](skills/blender-agent-sculpt/references/live.md) is an optional legacy handoff path. Install `agent_sculpt_workflow-0.1.0.zip` from disk in Blender Preferences and launch Blender from the configured shell. Select a local mesh in Object Mode and open the 3D Viewport sidebar, **局部精修**. Capture copies the current project including unsaved edits to the local `runtime` directory. The operator controls preview, verification and approval. Layer handoff requires the matching toolkit and a standard PowerShell 7 installation. It does not accept Batch or Studio results as live layers.
- [Agent skill](skills/blender-agent-sculpt/SKILL.md). Copy the entire `skills/blender-agent-sculpt` folder to the agent's skill directory. The skill ZIP includes reference guides and helper scripts. Keep the matching full toolkit for execution.

Use trusted copies of visible, unrigged, single-user neutral meshes. Keep the original input and complete job history together. Do not reuse signatures with changed code, inputs or recipes. Treat the working tree as private. Reports may contain local paths and coordinates. Offline execution is not a sandbox for untrusted data. Geometry checks do not certify appearance, animation, collisions with other objects, or production readiness.

## Test and build

Run `& $python -B -m unittest discover -s tests` and `& $python -B scripts/build_release.py dist` from a clean checkout. The destination must be new. The builder packages the explicit source list and writes `SHA256SUMS.txt`. See [validation notes](docs/VALIDATION.md), [release notes](CHANGELOG.md) and [licensing](NOTICE.md).
