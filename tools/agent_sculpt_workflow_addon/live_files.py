"""Fixed local exchange for Agent Sculpt. No server or arbitrary Blender instructions."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid

import bpy
import numpy as np

from . import core, identity

# The panel only launches the companion selected explicitly before startup.
_override = os.environ.get("BLENDER_AGENT_SCULPT_ROOT")
ROOT = Path(_override).resolve() if _override else Path(__file__).resolve().parents[2]
BASE = ROOT/"runtime"/"audit"/"agent-sculpt-live"
BUILD = "02f0899d78e3"
MAX_JSON = 128 << 20


def check(ok, why):
    if not ok:
        raise ValueError(why)


def identity_code(folder=None):
    folder = folder or Path(__file__).resolve().parent
    entries = sorted([*folder.glob("*.py"), folder/"blender_manifest.toml"])
    return core.digest([[p.name, sha(p)] for p in entries])


def check_host():
    check(os.name == "nt" and bpy.app.version == (5, 3, 0) and bpy.app.build_hash.decode() == BUILD,
          "现场交接仅支持已核验的 Windows Blender 5.3.0")
    check(_override and Path(_override).is_absolute(),
          "请先把 BLENDER_AGENT_SCULPT_ROOT 指向配套工具的绝对路径，再启动 Blender")
    check((ROOT/"blenderctl.ps1").is_file(), "未找到项目的公共入口")
    check(identity_code() == identity_code(ROOT/"tools"/"agent_sculpt_workflow_addon"),
          "现场插件与项目版本不符，请先核对安装版本")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def descriptor(path):
    return dict(file=str(path), expected_sha256=sha(path))


def path_for(folder):
    check(folder.parent == BASE and re.fullmatch("[a-f0-9]{32}", folder.name) and
          folder.resolve() == folder and not folder.is_symlink(), "交接目录不匹配")
    return folder


def read(path, limit=MAX_JSON):
    def pairs(rows):
        out = {}
        for key, value in rows:
            check(key not in out, "重复的 JSON 字段")
            out[key] = value
        return out
    path = Path(path)
    check(path.is_file() and not path.is_symlink() and path.stat().st_size <= limit,
          "缺少记录文件或文件过大 " + path.name)
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=pairs)
    check(isinstance(data, dict), "交接记录应是对象")
    return data


def publish(path, data):
    """Single writer, exclusive Windows rename. Never replace an existing record."""
    check(os.name == "nt" and path.resolve() == path and path.is_relative_to(BASE),
          "现场记录必须在项目独立目录内")
    check(not os.path.lexists(path), "已有同名记录，拒绝重复操作")
    raw = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode("utf8")
    check(len(raw) <= MAX_JSON, "交接记录超出限制")
    temp = path.parent / ("." + uuid.uuid4().hex + ".pending")
    with temp.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    temp.rename(path)


def selection_hash(obj):
    # Selection is not part of the protected mesh identity. Bind it separately
    # so even two sets of selected points of equal size are distinguishable.
    return core.digest([identity._block(c, "select", dtype=np.bool_)
                        for c in (obj.data.vertices, obj.data.edges, obj.data.polygons)])


def source_state(obj, before=None):
    before = identity.snapshot(obj) if before is None else before
    return dict(object=obj.name, context=core.context(), source_sha256=core.digest(before),
                selection_sha256=selection_hash(obj), visible=obj.visible_get())


def issue(obj):
    return dict(version=1, build=BUILD, plugin=identity_code(), session_id=uuid.uuid4().hex,
                gui_pid=os.getpid(), expires=time.time()+180, source=source_state(obj),
                dirty=bool(bpy.data.is_dirty), saved=bool(bpy.data.is_saved))


def valid(folder, ticket):
    path_for(folder)
    check(ticket["session_id"] == folder.name and ticket["version"] == 1 and
          ticket["build"] == BUILD and ticket["plugin"] == identity_code(),
          "会话已过期或插件版本不符")
    check(0 < ticket["expires"]-time.time() <= 181 and not (folder/"cancel.json").exists(),
          "交接已取消或超时，需重新交出快照")
