"""Read-only, separate Blender process. Compare stored cage, protected data and evaluated mesh."""
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True
tools = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(tools / "blenderctl"), str(tools)]

import bpy
import numpy as np
from protocol import read_json, atomic_json, digest
from batch_contract import implementation
from agent_sculpt_workflow_addon import core, identity
from agent_sculpt_batch.mesh import require
from sculpt_cold import eval_state


def verify(job):
    pre = read_json(job / "batch-preflight.json")
    target = job / "unverified.blend"
    require(os.getpid() != pre["pid"] and bpy.app.build_hash.decode() == pre["build"]
            and bpy.app.version == (5, 3, 0), "Cold host mismatch")
    require(pre["implementation_sha256"] == implementation(), "Implementation changed")
    sha = digest(target)
    require(sha == pre["sha256"], "Pending candidate changed")
    require(bpy.ops.wm.open_mainfile(filepath=str(target), load_ui=False, use_scripts=False) == {"FINISHED"},
            "Cold open failed")
    bpy.context.view_layer.update()
    require(Path(bpy.data.filepath).samefile(target) and core.context() == pre["context"],
            "Unexpected candidate or saved context")
    obj = core.target(pre["object"])
    require(obj.data.use_mirror_x == pre["edit_mirror_x"], "Saved X mirror state differs")
    actual = identity.snapshot(obj)
    changed = identity.diff(pre["expected"], actual)
    require(not changed, "Cold protected identity differs: " + str(changed))
    if obj.data.shape_keys:
        require(np.array_equal(core.coords(obj.data.vertices),
                               core.coords(obj.data.shape_keys.reference_key.data)), "Cold Basis mismatch")
    evaluated = eval_state(obj)
    require(evaluated == pre["evaluated"], "Cold evaluated surface differs")
    require(sha == digest(target), "File changed during independent load")
    return dict(ok=True, pid=os.getpid(), action="batch", sha256=sha, build=pre["build"],
                object=obj.name, edit_mirror_x=bool(obj.data.use_mirror_x),
                control_sha256=actual["hashes"]["position"], evaluated=evaluated,
                identity_sha256=core.digest(actual), protected_changes=changed)


if __name__ == "__main__":
    directory = Path(sys.argv[sys.argv.index("--") + 1])
    try:
        result = verify(directory)
    except Exception as exc:
        atomic_json(directory / "batch-cold.json", dict(ok=False, reason=str(exc)))
        raise
    atomic_json(directory / "batch-cold.json", result)
