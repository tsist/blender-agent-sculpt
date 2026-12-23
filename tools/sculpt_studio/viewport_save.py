"""Commit an isolated viewport edit to a new file, then reopen it independently.

This certifies a save round trip, not artistic quality. The original working
session is never reloaded, and failures never return a candidate descriptor.
"""
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve()
if __name__ == "__main__":
    sys.dont_write_bytecode = True
for directory in (HERE.parents[1], HERE.parents[1] / "blenderctl"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import bpy
import numpy as np
from agent_sculpt_workflow_addon import core, identity
from filesystem import FileGuard
from fit_job_win import Tree, identity as process_identity
from protocol import atomic_json, digest, read_json
from sculpt_cold import eval_state


BUILD = "02f0899d78e3"
PREFLIGHT = "viewport-preflight.json"
RESULT = "viewport-cold.json"
FILENAME = "candidate.blend"


def protected(obj, original=None, layer=None):
    """Compare with the incoming mesh. Exclude only editable sculpt data."""
    m=obj.data
    result=(identity.snapshot(obj) if original is None else
            identity.baseline(obj,original,added_keys=[layer] if layer else []))
    skip=set(m.uv_layers.keys()) | {'.sculpt_mask','.sculpt_face_set'}
    result['hashes']['attributes']=identity._sha([
        identity._attrs(m,skip),m.has_custom_normals,
        identity._block(m.polygons,'use_smooth',dtype=np.bool_)])
    if original is not None:
        changes=identity.diff(original,result)
        _need(not changes,"原有网格、绑定或属性已发生改变 "+", ".join(changes))
    return result


def _need(ok, msg):
    if not ok:
        raise ValueError(msg)


def _check_host():
    _need(bpy.app.version == (5, 3, 0) and bpy.app.build_hash.decode() == BUILD,
          "雕刻工作副本要求 Blender 5.3.0 构建 " + BUILD)


def _inspect(obj, layer, controls=None):
    bpy.context.view_layer.update()
    _need(obj == core.target(obj.name) and not obj.data.is_editmode,
          "请先退出截面观察并返回当前工作网格")
    keys = obj.data.shape_keys
    if controls:
        rig = obj.find_armature()
        _need(layer is None and rig and all(
            name in rig.pose.bones and list(rig.pose.bones[name].scale) == scale
            for name, scale in controls.items()), "仅控件基型的缩放或工作层发生变化")
    else:
        _need(isinstance(layer, str) and layer and keys and keys.use_relative,
              "缺少已确认的相对工作形态键")
        k = keys.key_blocks.get(layer)
        _need(k and k != keys.reference_key and k.relative_key == keys.reference_key
              and not k.vertex_group and not k.mute and abs(k.value - 1.) < 1.e-6
              and not obj.show_only_shape_key, "工作形态键已被移除、改名、单显或修改")
    # snapshot includes every key's coordinates, relative key, group, settings,
    # drivers and rig, mesh attributes, topology, UVs, weights and modifiers.
    snapshot = identity.snapshot(obj)
    evaluated = eval_state(obj)
    _need(evaluated["vertices"] > 0, "求值结果为空，无法交接")
    return dict(context=core.context(), identity=snapshot, layer=layer,
                evaluated=evaluated, edit_mirror_x=bool(obj.data.use_mirror_x))


def _inspect_copy(obj, layer, fitting, controls=None):
    if fitting:
        # Blender excludes disabled objects from evaluation. Cold matrices may
        # be identity, while a warm window still has last frame's transforms.
        # Evaluate the same dependencies on both sides, then restore visibility
        # before taking the full original snapshot. Do not omit their hashes.
        hidden = [bpy.context.view_layer.objects[n] for n in fitting["hide_objects"]]
        _need(all(q.hide_render and q.hide_viewport for q in hidden),
              "审形附件的隐藏状态不一致")
        try:
            for q in hidden:
                q.hide_viewport = False
            bpy.context.view_layer.update()
        finally:
            for q in hidden:
                q.hide_viewport = True
            bpy.context.view_layer.update()
    return _inspect(obj, layer, controls)


def _verify(folder, expected):
    _check_host()
    pid, birth = process_identity()
    pre = read_json(folder / PREFLIGHT, expected_sha256=expected)
    path = folder / FILENAME
    _need(bpy.app.background and pid != pre["pid"] and pre["build"] == BUILD,
          "必须使用独立的后台 Blender 重开")
    _need(pre["verifier"] == digest(HERE), "重开程序已变更")
    _need(digest(path) == pre["sha256"], "候选文件在重开前发生变更")
    _need(bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
          == {"FINISHED"}, "重开候选失败")
    _need(Path(bpy.data.filepath).samefile(path), "重开的不是指定候选")
    target = core.target(pre["object"])
    if "review_hide" in pre:
        _need(not target.hide_get() and all(bpy.context.view_layer.objects[n].hide_get()
              for n in pre["review_hide"]), "审形视图的隐藏状态未保留")
    saved = _inspect_copy(target, pre["before"]["layer"], pre.get("fitting"), pre.get("controls"))
    if "fitting" in pre:
        from sculpt_studio.fitting_copy import bounds
        spec = pre["fitting"]
        floor, height = bounds(target)
        root = target.find_armature().pose.bones[spec["root"]]
        _need(abs(floor) < .0001 and abs(height - spec["height_m"]) <= .0001
              and max(abs(s - spec["scale"]) for s in root.scale) < 1.e-6
              and list(root.location) == spec["location"]
              and all(bpy.data.objects[n].hide_render and bpy.data.objects[n].hide_viewport
                      for n in spec["hide_objects"]), "重开后根控、显示或尺寸发生改变")
    old = pre["before"]
    changed = identity.diff(old["identity"], saved["identity"])
    changed.extend(k for k in ("context", "edit_mirror_x", "evaluated", "layer")
                   if old[k] != saved[k])
    _need(not changed, "重开后内容不同 " + ", ".join(changed))
    _need(digest(path) == pre["sha256"], "候选文件在重开期间发生变更")
    return dict(ok=True, pid=pid, birth=birth, host_pid=pre["pid"], build=BUILD,
                prepared=expected, object=target.name, layer=saved["layer"],
                sha256=pre["sha256"], hashes=saved["identity"]["hashes"],
                shape_keys=saved["identity"]["shape_key_names"],
                evaluated=saved["evaluated"], protected_changes=changed,
                snapshot_sha256=core.digest(saved))


def save(obj, folder, layer: str | None, *, fitting=None, controls=None, review_hide=None):
    """Save a copy in a private absolute job directory. Never retry in place."""
    _check_host()
    folder = Path(folder)
    _need(folder.is_absolute() and folder.is_dir(), "需要已新建的绝对作业目录")
    candidate, preflight, output = (folder / n for n in (FILENAME, PREFLIGHT, RESULT))
    with FileGuard(folder, directory=True):
        _need(not any(os.path.lexists(p) for p in (candidate, preflight, output)),
              "已有候选或验证记录，请使用新作业目录")
        _need(not (controls and fitting), "请将基型和标定分开保存")
        before = _inspect_copy(obj, layer, fitting, controls)
        original = bpy.data.filepath
        # Exclusive claim also blocks another caller in this same job directory.
        with (folder / "viewport-save.json").open("x", encoding="utf-8") as claim:
            json.dump(dict(pid=os.getpid(), object=obj.name, layer=layer,
                           snapshot_sha256=core.digest(before)), claim, ensure_ascii=False)
        _need(not os.path.lexists(candidate), "目标文件已存在")
        _need(bpy.ops.wm.save_as_mainfile(filepath=str(candidate), copy=True,
                                           relative_remap=True, check_existing=True)
              == {"FINISHED"} and bpy.data.filepath == original,
              "无法另存为工作副本或原会话路径已变更")
        with FileGuard(candidate) as guard:
            sha = guard.sha256()
            pre = dict(before=before, object=obj.name, sha256=sha, pid=os.getpid(),
                       build=BUILD, verifier=digest(HERE))
            if fitting is not None:
                pre["fitting"] = fitting
            if controls:
                pre["controls"] = controls
            if review_hide is not None:
                pre["review_hide"] = review_hide
            atomic_json(preflight, pre)
            expected = digest(preflight)
            cmd = [bpy.app.binary_path, "--background", "--factory-startup",
                   "--disable-autoexec", "--offline-mode", "--threads", "1",
                   "--python-exit-code", "23", "--python", str(HERE),
                   "--", str(folder), expected]
            # The project's Windows Job Object wrapper launches hidden, holds
            # a process handle and cannot terminate another Blender window.
            with Tree(cmd, folder, dict(os.environ)) as child:
                status = child.poll(100_000)
                if status is None:
                    raise TimeoutError("独立重开超过 100 秒，候选未经核验")
                _need(output.is_file(), f"重开进程退出码 {status}，没有核验回执")
                reply = read_json(output)
                _need(status == 0 and reply.get("ok") is True,
                      reply.get("reason") or f"重开验证失败，退出码 {status}")
                _need((reply["pid"], reply["birth"]) == (child.pid, child.birth)
                      and reply["host_pid"] == os.getpid() and child.pid != os.getpid()
                      and reply["prepared"] == expected and reply["build"] == BUILD
                      and reply["object"] == obj.name and reply["layer"] == layer
                      and reply["sha256"] == sha and not reply["protected_changes"]
                      and reply["snapshot_sha256"] == core.digest(before),
                      "重开回执未绑定到本次启动、工作层或候选")
            _need(guard.sha256() == sha and digest(preflight) == expected,
                  "验证期间候选或核验记录发生变更")
    return dict(candidate=dict(file=str(candidate), expected_sha256=sha),
                cold_open=True, layer=layer, object=obj.name, build=BUILD,
                pid=os.getpid(), cold_pid=reply["pid"],
                cold_report=dict(file=str(output), expected_sha256=digest(output)),
                preflight=dict(file=str(preflight), expected_sha256=expected))


if __name__ == "__main__":
    directory, expected_sha = sys.argv[sys.argv.index("--") + 1:]
    directory = Path(directory)
    try:
        receipt = _verify(directory, expected_sha)
    except Exception as exc:
        atomic_json(directory / RESULT, dict(ok=False, pid=os.getpid(), reason=str(exc)))
        raise
    atomic_json(directory / RESULT, receipt)
