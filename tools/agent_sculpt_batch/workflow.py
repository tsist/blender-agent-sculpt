"""Disk-only public batch worker. Launched by blenderctl in a fresh background process."""
import sys
import time
import bpy
from batch_contract import implementation, normalize
from protocol import Failure, atomic_json, digest
from sculpt_workflow import open_source
from agent_sculpt_workflow_addon import core
from . import adapter
from .mesh import require


def execute(m, job, code):
    open_source(m["source"])
    if sys.platform == "linux" and m["mode"] in ("apply", "replay", "undo"):
        require(not bpy.data.libraries and not bpy.utils.blend_paths(absolute=True, packed=False, local=False),
                "Linux saved candidates require a self-contained local project without external dependencies")
    obj = core.target(m["object"])
    snapshot = core.snapshot(obj)
    key = adapter.target_id(snapshot, m["source"])
    blocked = adapter.blockers(obj, snapshot)
    cage = adapter.cage_from(obj)
    if m["mode"] == "query":
        return dict(snapshot=snapshot, target=key, blocked=blocked, **adapter.query(cage, m.get("query", {})))
    require(not blocked, "Requires a clean independent neutral cage: " + str(blocked))
    from .edition import edit
    return edit(m, job, code, obj, snapshot, cage, key)


def run(command, params, job):
    start = time.monotonic()
    m = normalize(params, command)["manifest"]
    build = bpy.app.build_hash.decode()
    if bpy.app.version != (5, 3, 0) or build != "02f0899d78e3":
        raise Failure("UNSUPPORTED", "Batch requires the verified Blender 5.3.0 build")
    code = implementation()
    try:
        result = execute(m, job, code)
        require(code == implementation(), "Implementation changed during batch operation")
        report = dict(version=1, action="batch", blender=bpy.app.version_string, build=build,
                      implementation_sha256=code, context=core.context(), **m, result=result,
                      seconds=time.monotonic() - start)
        out = job / "batch-report.json"
        atomic_json(out, report)
        info = dict(action="batch", mode=m["mode"], seconds=report["seconds"],
                    report=dict(file=str(out), expected_sha256=digest(out)), gui_state="not_observed")
        for k in ("target", "blocked", "signature", "candidate", "cold_open", "cold_report", "summary", "ready"):
            if k in result:
                info[k] = result[k]
        return info
    except (TypeError, KeyError, ValueError, IndexError, ArithmeticError) as exc:
        raise Failure("VALIDATION_FAILED", str(exc)) from exc
