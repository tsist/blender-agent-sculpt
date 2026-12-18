"""Offline visual evidence. Render numerical overlays over the *original* board PNG."""
import base64
import html
from pathlib import Path

import bpy
import numpy as np

from . import core, projection


def diagram(obj, source, marks, report, selection, moved=(), outside=()):
    """No occlusion inference. Overlay the entire declared footprint for depth review."""
    view = projection.View(source, marks["view"], report)
    roles = dict(core=selection["core"], falloff=selection["falloff"], fixed=selection["fixed"],
                 moved=moved, outside=outside)
    matrix = np.array(obj.matrix_world)
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(graph).data
    points = core.coords(mesh.vertices) @ matrix[:3, :3].T + matrix[:3, 3]
    if any(m.show_viewport for m in obj.modifiers):
        mapping, _ = projection._face_map(obj, graph)
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        starts = core.read(mesh.polygons, "loop_start")
        total = core.read(mesh.polygons, "loop_total")
        corners = core.read(mesh.loops, "vertex_index")
        mids = np.add.reduceat(points[corners], starts, axis=0)/total[:, None]
        orig = obj.data
        src = core.read(orig.loops, "vertex_index")
        start = core.read(orig.polygons, "loop_start")
        def positions(ids):
            incident = np.logical_or.reduceat(np.isin(src, ids), start)
            return mids[(mapping >= 0) & incident[mapping]]
        mode = "求值后与控制点相邻、可追溯的面中心，含背面。省略遮罩切边生成面。彩点仅表示控制范围。"
    else:
        def positions(ids):
            return points[list(ids)]
        mode = "原始网格上的点位投影，含背面。重合点和同一像素上的点可能互相遮挡。"
    projected = {}
    for role, ids in roles.items():
        if not len(ids):
            projected[role] = []
            continue
        world = positions(ids)
        clip = world @ view.clip[:, :3].T + view.clip[:, 3]
        valid = (clip[:, 3] > 0) & (np.abs(clip[:, 2]) <= clip[:, 3])
        pixels = view.screen(world[valid])
        inside = ((pixels >= view.xy) & (pixels < view.xy + view.w)).all(axis=1)
        projected[role] = np.unique(np.rint(pixels[inside]).astype(int), axis=0).tolist()
    return dict(roles=projected, mode=mode, image=marks["view"]["image"], wh=view.shape,
                counts={k: len(v) for k, v in roles.items()})


def _data(item):
    raw = Path(item["file"]).read_bytes()
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Only captured PNG boards can be embedded")
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _page(title, subtitle, body):
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';img-src data:;style-src 'unsafe-inline'">
<title>""" + html.escape(title) + """</title>
<style>
*{box-sizing:border-box} body{margin:0 auto;max-width:1460px;padding:3.5vw;background:#10151a;color:#eef0f2;
font:16px/1.65 "Microsoft YaHei UI","Segoe UI",sans-serif}h1,h2,p{margin:0 0 .7em} h1{font-size:clamp(22px,3vw,34px);font-weight:600}
header{border-bottom:1px solid #37434d;padding-bottom:1em;margin-bottom:1.8em}small{color:#86dfcf;letter-spacing:.12em}
p{color:#b0bcc6;overflow-wrap:anywhere}h2{font-size:19px}figure{margin:0}figcaption{padding:.5em 0}section{margin:1em 0 2em}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}img,svg{width:100%;display:block;border-radius:8px}
.frame{max-width:980px;margin:1.3em auto}label{margin-right:1.3em;cursor:pointer}input{accent-color:#70d6cb}
strong{font-variant-numeric:tabular-nums} @media(max-width:760px){.pair{grid-template-columns:1fr}}
</style><body><header><small>BLENDER　/　局部精修　·　视口记录</small><h1>""" + html.escape(title) + \
        "</h1><p>" + html.escape(subtitle) + "</p></header>" + body + "</body></html>"


def footprint(diag, hits, intent, passed=None):
    palette = {"core": ("核心", "#49d8cf"), "falloff": ("衰减", "#e8b45c"),
               "fixed": ("显式固定", "#8e99ff"), "moved": ("实动", "#ffdb4e"),
               "outside": ("越界", "#ff5373")}
    controls, geometry = [], []
    for key, (label, color) in palette.items():
        n = diag["counts"][key]
        if not n and key not in ("core", "outside"):
            continue
        if key == "outside" and passed is None:
            continue
        controls.append(f'<input type="checkbox" checked id="{key}"><label style="color:{color}" '
                        f'for="{key}">{label} <strong>{n:,}</strong></label>'
                        f'<style>#{key}:not(:checked)~.frame .{key}{{display:none}}</style>')
        # One path per class keeps large projected records interactive.
        r = 2 if key != "outside" else 4
        d = "".join(f"M{x-r} {y}h{2*r}" for x, y in diag["roles"][key])
        geometry.append(f'<path class="{key}" d="{d}" stroke="{color}" stroke-width="{r*1.6}" '
                        'stroke-linecap="round" opacity=".8" fill="none"/>')
    for mark in hits:
        x, y = mark["pixel"]
        geometry.append(f'<circle cx="{x}" cy="{y}" r="7" fill="none" stroke="#fff" stroke-width="2"/>')
    w, h = diag["wh"]
    body = "".join(controls) + f'<div class="frame"><svg viewBox="0 0 {w} {h}">' + \
        f'<image href="{_data(diag["image"])}" width="{w}" height="{h}"/>' + \
        "".join(geometry) + '</svg></div><p>白圈为原图命中。' + html.escape(diag["mode"]) + \
        " 数量按原始点号统计。未列入允许区的其余点全部固定。</p>"
    title = "定位与保护范围" if passed is None else ("控制网格复核通过" if passed else "控制网格复核有问题")
    return _page(title, intent, body)


def armatures(obj):
    return {m.object.name: frozenset(b.name for b in m.object.pose.bones)
            for m in obj.modifiers if m.type == "ARMATURE" and m.show_viewport and m.object
            and m.object.type == "ARMATURE" and m.object.pose and m.object.data.pose_position == "POSE"}


def compare_views(source, candidate, pairs, load, intent, *, target, source_rigs):
    ctx = core.context()
    rows, body = [], []
    directions = {}
    pose = None
    labels = {"overall": "全貌", "detail": "局部", "holdout": "留出角度", "material": "材质"}
    for pair in pairs:
        role = pair["role"]
        docs = [load(pair[side]["report"]) for side in ("before", "after")]
        frames = [projection.View(desc, pair[side], doc, visual_target=target) for side, desc, doc in
                  zip(("before", "after"), (source, candidate), docs)]
        tiles = [doc["tiles"][pair[side].get("tile", 0)] for doc, side in zip(docs, ("before", "after"))]
        for field in ("mode", "projection", "preset", "rect", "lens", "solid_color", "matcap",
                      "wire_opacity", "wire_threshold", "studio_light", "frame", "subframe"):
            if tiles[0].get(field) != tiles[1].get(field):
                raise ValueError("Different " + field + " in " + role)
        for field in ("scene", "view_layer", "focus_objects", "isolate", "gpu_backend", "overlays"):
            if docs[0].get(field) != docs[1].get(field):
                raise ValueError("Different " + field + " in " + role)
        a, b = frames
        if a.pose != b.pose or (rows and a.pose != pose):
            raise ValueError("Different temporary poses within or across comparison views: " + role)
        if not rows:
            pose = a.pose
            if pose is not None:
                bones = {x["bone"] for x in pose["channels"]}
                for rigs in (source_rigs, armatures(core.target(target))):
                    if not bones <= rigs.get(pose["armature"], frozenset()):
                        raise ValueError("Pose controls do not match the target armature")
                channels = "，".join(f'{x["bone"]} {x["axis"]}={x["actual"]:.8g}' for x in pose["channels"])
                body.append("<p>临时姿态 · " + html.escape(pose["armature"]) + "　" +
                            html.escape(channels) + "。局部位置读数，未写回工程。仅供看图，不能拾取。</p>")
        if a.shape != b.shape or a.record != b.record:
            raise ValueError("Camera, projection or actual framing differs in " + role)
        direction = np.array(a.record["world_to_view"])[2, :3]
        if role in directions:
            raise ValueError("Repeated review view role " + role)
        directions[role] = direction
        rows.append(dict(role=role, label=a.label, projection_sha256=core.digest(a.record),
                         rect=tiles[0]["rect"], mode=tiles[0]["mode"], context=ctx))
        if pose is not None:
            rows[-1]["sculpt_pose"] = pose
        body.append(f'<section><h2>{labels[role]}　·　{html.escape(a.label)}</h2><div class="pair">')
        for side, label in (("before", "原版"), ("after", "候选")):
            body.append(f'<figure><figcaption>{label}</figcaption><img alt="{label}" src="{_data(pair[side]["image"])}"></figure>')
        body.append("</div></section>")
    if not {"overall", "detail", "holdout"} <= directions.keys():
        raise ValueError("Supply overall, detail and holdout views")
    if any(np.linalg.norm(directions["holdout"]-directions[k]) < .01 for k in ("detail", "overall")):
        raise ValueError("Use a different direction for the held-out view")
    body.append("<p>视口参数与来源已核对。是否改善、是否有新穿插、留出角是否确实未参与调整，仍须结合修改记录和动作审看。</p>")
    return rows, _page("同机位对照", intent, "".join(body))
