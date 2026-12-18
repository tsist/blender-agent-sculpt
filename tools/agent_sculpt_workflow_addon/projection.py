"""Bind a board pixel to an unoccluded source face. Never convert a screenshot index to a vertex ID."""
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .core import read, coords, context, millimeters, digest


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _pose_record(pose, target):
    """Validate a disposable one-shot pose witness, never a valid picking surface."""
    def name(s):
        return (type(s) is str and s and s == s.strip() and len(s.encode("utf8")) <= 255
                and all(ord(c) >= 32 for c in s))

    def number(n):
        return type(n) in (float, int) and math.isfinite(n)

    def matrix(m):
        return (isinstance(m, list) and len(m) == 4 and
                all(isinstance(row, list) and len(row) == 4 and all(number(x) for x in row) for row in m)
                and m[3] == [0, 0, 0, 1])

    _check(isinstance(pose, dict) and set(pose) == {"object", "armature", "channels", "rig_world"}
           and pose["object"] == target and name(target) and name(pose["armature"]) and matrix(pose["rig_world"])
           and isinstance(pose["channels"], list) and 1 <= len(pose["channels"]) <= 64,
           "Missing or mismatched temporary pose record")
    keys, bone_matrices = [], {}
    for c in pose["channels"]:
        _check(isinstance(c, dict) and set(c) == {"bone", "axis", "value", "actual", "pose_matrix"}
               and name(c["bone"]) and c["axis"] in ("X", "Y", "Z") and matrix(c["pose_matrix"])
               and number(c["value"]) and -100 <= c["value"] <= 100 and number(c["actual"])
               and math.isclose(c["actual"], c["value"], rel_tol=1e-6, abs_tol=1e-10),
               "Missing or divergent temporary pose channel")
        _check(bone_matrices.setdefault(c["bone"], c["pose_matrix"]) == c["pose_matrix"],
               "Different matrices for one bone")
        keys.append((c["bone"], c["axis"]))
    _check(keys == sorted(set(keys)), "Repeated or unordered temporary pose channels")
    return pose


class View:
    def __init__(self, source, view, report, *, visual_target=None):
        out = report["output_png"]
        _check(report["ok"] and report["source_unchanged"] and
               Path(report["source_file"]).resolve() == Path(source["file"]).resolve() and
               report["source_sha256"] == source["expected_sha256"], "Old view or wrong source")
        _check(Path(out["file"]).resolve() == Path(view["image"]["file"]).resolve() and
               out["sha256"] == view["image"]["expected_sha256"], "Screenshot and report differ")
        _check(report["blender_build"] == bpy.app.build_hash.decode(), "Different Blender build")
        _check(not report["isolate"], "Use an unisolated view to check occluders")
        tile = report["tiles"][view.get("tile", 0)]
        ctx = context()
        _check((report["scene"], report["view_layer"], tile["frame"], tile["subframe"]) ==
               (ctx["scene"], ctx["view_layer"], ctx["frame"], ctx["subframe"]),
               "Scene, view layer or pose frame differs")
        p = tile.get("projection_record", {})
        _check(type(p.get("version")) is int and p["version"] in (1, 2)
               and p.get("crop") == "center_square_align_corners",
               "Re-capture with projection support")
        self.pose = None
        if p["version"] == 2:
            _check(visual_target is not None, "Temporary pose views are for visual comparison only")
            _check(len(report["tiles"]) == 1 and tile["mode"] == "solid" and tile["projection"] == "ORTHO"
                   and p.get("is_perspective") is False, "Use a single solid orthographic pose view")
            self.pose = _pose_record(p.get("sculpt_pose"), visual_target)
        else:
            _check("sculpt_pose" not in p, "Unexpected temporary pose in ordinary projection")
        _check(tile["has_content"] and tile["mode"] in {"solid", "solid_wire", "matcap", "face_orientation"}
               and not any(p[k] for k in ("xray", "clip_planes", "local_view", "backface_culling")),
               "Use an opaque geometry view without X-ray, culling or clipping")
        _check(not report.get("overlays"), "Use a clean view without overlays for picking")
        self.width, self.height = p["region_wh"]
        self.n = min(self.width, self.height)
        self.offset = np.array([(self.width-self.n)//2, (self.height-self.n)//2])
        x, y, w, h = tile["rect"]
        _check(w == h and self.n > 1 and w > 1 and x >= 0 and y >= 0 and
               x+w <= out["width"] and y+h <= out["height"], "Invalid tile or crop")
        self.xy = np.array([x, y])
        self.w = w
        self.record = p
        self.clip = np.array(p["world_to_clip"], dtype=float)
        _check(self.clip.shape == (4, 4) and np.isfinite(self.clip).all() and
               abs(np.linalg.det(self.clip)) > 1e-20, "Invalid projection")
        self.inv = np.linalg.inv(self.clip)
        self.center = np.array(p["view_location"])
        self.label = tile["label"]
        self.shape = [out["width"], out["height"]]

    def ray(self, pixel):
        xy = np.array(pixel) - self.xy
        _check((xy >= 0).all() and (xy < self.w).all(), "Pixel outside image tile")
        region = self.offset + xy * ((self.n-1)/(self.w-1)) + 0.5
        x, y = (region / [self.width, self.height] * 2. - 1.) * [1, -1]
        h = np.array([[x, y, -1., 1.], [x, y, 1., 1.]]) @ self.inv.T
        _check((np.abs(h[:, 3]) > 1e-14).all(), "Invalid clip depth")
        near, far = h[:, :3] / h[:, 3, None]
        distance = float(np.linalg.norm(far-near))
        _check(distance > 1e-10, "Empty ray")
        return Vector(near), Vector((far-near)/distance), distance

    def screen(self, world):
        p = np.asarray(world)
        h = p @ self.clip[:, :3].T + self.clip[:, 3]
        clip = h[..., :2] / h[..., 3, None]
        raw = (clip * [1., -1.] + 1.) * [.5*self.width, .5*self.height] - .5
        return (raw - self.offset) * ((self.w-1)/(self.n-1)) + self.xy


def _points(marks):
    if "points" in marks:
        return marks["points"], False
    poly = np.array(marks["polygon"])
    step = marks.get("spacing_px", 8)
    low, high = poly.min(0), poly.max(0)
    _check(np.prod(np.ceil((high-low)/step)) <= 65536, "Lasso sampling grid too large")
    points = []
    for y in np.arange(low[1]+.5*step, high[1], step):
        a = poly
        b = np.roll(poly, -1, 0)
        mid = (a[:, 1] > y) != (b[:, 1] > y)
        a, b = a[mid], b[mid]
        cuts = np.sort(a[:, 0]+(y-a[:, 1])*(b[:, 0]-a[:, 0])/(b[:, 1]-a[:, 1]))
        for x in np.arange(low[0]+.5*step, high[0], step):
            if np.searchsorted(cuts, x) % 2:
                points.append([float(x), float(y)])
    _check(0 < len(points) <= 2048, "Empty or over 2048 lasso samples, adjust spacing_px")
    return points, True


def _structure(mesh):
    return [read(mesh.loops, "vertex_index"), read(mesh.polygons, "loop_total"),
            read(mesh.polygons, "material_index")]


def _same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def _masked_subset(clone, field, visible_ids, visible_structure, visible_positions):
    """A terminal mask may drop entire faces. Prove the exact surviving subset on the clone."""
    stack = [m for m in clone.modifiers if m.show_viewport]
    _check([m.type for m in stack] in (["MASK"], ["SUBSURF", "MASK"]) and
           stack[-1].mode == "VERTEX_GROUP",
           "Missing source faces after evaluation")

    def records(ids, structure, positions):
        # IDs alone cannot prove a subset. Include material, winding and each
        # evaluated corner in the comparison, preserving duplicate multiplicity.
        vertices, lengths, materials = structure
        corners = positions[vertices].tobytes()
        offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)] * positions.strides[0]
        return [(int(i), int(mat), corners[a:b]) for i, mat, a, b in
                zip(ids, materials, offsets[:-1], offsets[1:])]

    stack[-1].show_viewport = False
    bpy.context.view_layer.update()
    full = clone.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    _check(len(visible_ids) < len(full.polygons) <= 500000, "Unbounded or unchanged mask")
    attr = full.attributes.get(field)
    _check(attr and attr.domain == "FACE" and attr.data_type == "INT", "Lost pre-mask trace")
    all_ids = read(attr.data, "value")-1
    _check(np.array_equal(np.unique(all_ids), np.arange(len(clone.data.polygons))),
           "Incomplete face lineage before mask")
    # A smooth mask may generate *other* faces along the cut. Keep them in
    # the first-hit BVH as occluders, but never map them to a control face.
    from collections import Counter
    visible = records(visible_ids, visible_structure, visible_positions)
    counts = Counter(visible)
    before = Counter(records(all_ids, _structure(full), coords(full.vertices)))
    return np.array([counts[k] == before[k] == 1 for k in visible], dtype=bool)


def _face_map(obj, dg):
    """Trace face lineage with an integer attribute on an independent in-memory clone."""
    evaluated = obj.evaluated_get(dg)
    mesh = evaluated.data
    if not any(m.show_viewport for m in obj.modifiers):
        _check(len(mesh.vertices) == len(obj.data.vertices) and _same(_structure(obj.data), _structure(mesh)),
               "Unproven control cage")
        return None, None
    _check(not any(m.show_viewport and m.type in {"BOOLEAN", "REMESH", "SKIN", "DECIMATE", "MIRROR",
                                                  "SOLIDIFY", "ARRAY", "MULTIRES", "WELD"} for m in obj.modifiers),
           "Topology mapping not supported for this stack")
    _check(len(mesh.polygons) <= 500000 and obj.data.users == 1, "Need a verified mapping on an isolated copy")
    expected = _structure(mesh)
    positions = coords(mesh.vertices)
    orig = obj.data
    clone = obj.copy()
    temp = orig.copy()
    clone.data = temp
    try:
        tag = temp.attributes.new("AS_face_lineage", "INT", "FACE")
        field = tag.name
        tag.data.foreach_set("value", np.arange(1, len(temp.polygons)+1, dtype=np.int32))
        bpy.context.scene.collection.objects.link(clone)
        bpy.context.view_layer.update()
        e = clone.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        attr = e.attributes.get(field)
        _check(attr and attr.data_type == "INT" and attr.domain == "FACE", "Modifier lost the face lineage")
        ids = read(attr.data, "value") - 1
        _check(len(ids) == len(expected[1]) and (ids >= 0).all() and (ids < len(orig.polygons)).all() and
               _same(expected, _structure(e)) and np.array_equal(positions, coords(e.vertices)),
               "Mapped copy differs from the visible surface")
        _check(np.array_equal(read(orig.polygons, "material_index")[ids], expected[2]),
               "Modifier changed the mapped material")
        # Subdivision and deformation preserve a nonempty regular set of children per source face.
        multiplicity = np.bincount(ids, minlength=len(orig.polygons))
        # FromPolygons can pick the opposite diagonal on a nonplanar quad.
        # Use Blender's real loop triangles, retaining their face lookup.
        e.calc_loop_triangles()
        polys = read(e.loop_triangles, "vertices", 3)
        lookup = read(e.loop_triangles, "polygon_index")
        tree = (BVHTree.FromPolygons(positions.tolist(), polys.tolist(), all_triangles=True), lookup)
        if multiplicity.min() == 0 or any(m.type == "MASK" and m.show_viewport and m.use_smooth
                                          for m in obj.modifiers):
            verified = _masked_subset(clone, field, ids, expected, positions)
            ids[~verified] = -1
    finally:
        bpy.data.objects.remove(clone, do_unlink=True)
        if not temp.users:
            bpy.data.meshes.remove(temp)
        bpy.context.view_layer.update()
    return ids, tree


def _layer(obj, face, point, marks):
    mesh = obj.data
    poly = mesh.polygons[face]
    ids = list(poly.vertices)
    mat = obj.material_slots[poly.material_index].name if poly.material_index < len(obj.material_slots) else ""
    if "material" in marks and mat != marks["material"]:
        return None, "material"
    if "group" in marks:
        g = obj.vertex_groups.get(marks["group"])
        _check(g, "Missing visible-layer group")
        good = [i for i in ids if any(vg.group == g.index and vg.weight > 0 and
                                       vg.weight >= marks.get("min_weight", 0.5)
                                       for vg in mesh.vertices[i].groups)]
        if len(good) != len(ids):
            return None, "group"
    if "axis" in marks:
        a, b = marks["depth_mm"]
        if not a <= point["XYZ".index(marks["axis"])] * millimeters() <= b:
            return None, "depth"
    return (ids, mat), None


def pick(obj, source, marks, report):
    view = View(source, marks["view"], report)
    _check(obj.visible_get(), "Hidden object")
    points, lasso = _points(marks)
    if lasso:
        for p in marks["polygon"]:
            view.ray(p)
    mapping, tree = _face_map(obj, bpy.context.evaluated_depsgraph_get())
    dg = bpy.context.evaluated_depsgraph_get()
    inv = obj.matrix_world.inverted()
    seeds = set()
    hits = []
    rejected = {}
    for pixel in points:
        ray, direction, distance = view.ray(pixel)
        visible, pos, _, fid, first, matrix = bpy.context.scene.ray_cast(dg, ray, direction, distance=distance)
        if not visible or first != obj or not np.allclose(np.array(matrix), np.array(obj.matrix_world), rtol=0, atol=1e-7):
            key = "occluded" if visible else "miss"
            rejected[key] = rejected.get(key, 0) + 1
            continue
        if mapping is not None:
            bvh, lookup = tree
            v, _, triangle, _ = bvh.ray_cast(inv @ ray, (inv.to_3x3() @ direction).normalized())
            _check(v is not None and (obj.matrix_world @ v-pos).length*millimeters() < .03,
                   "First intersection disagrees with the mapped face")
            i = int(lookup[triangle])
            orig = int(mapping[i])
            _check(orig >= 0, "No exact pre-mask face at this hit")
            _check(fid in (orig, i, -1), "Scene and face-trace mappings disagree")
        else:
            orig, i = fid, fid
        _check(0 <= orig < len(obj.data.polygons), "Missing source hit")
        error = float(np.linalg.norm(view.screen(pos)-pixel))
        _check(error < .5, "Hit deviates from the marked pixel")
        layer, reason = _layer(obj, orig, pos, marks)
        if reason:
            rejected[reason] = rejected.get(reason, 0)+1
            continue
        ids, mat = layer
        seeds.update(ids)
        hits.append(dict(pixel=pixel, surface_face=i, source_face=orig, vertices=ids, material=mat,
                         world_mm=(np.array(pos)*millimeters()).tolist(), error_px=error))
    _check(hits and (lasso or not rejected), "Missed or wrong-layer marks: " + str(rejected))
    _check(not (lasso and set(rejected)-{"miss"}), "Lasso spans occluders or conflicting layers: " + str(rejected))
    return dict(seeds=sorted(seeds), hits=hits, rejected=rejected, label=view.label,
                mapping="evaluated_face_trace" if tree else "unchanged_topology",
                projection_sha256=digest(view.record))
