"""Read a brush region directly from an object-mode Blender mesh.

Work on the base cage. A face pick is a polygon index on this mesh, never an
index from a subdivided copy. Compute once before a stroke and reuse the result
while adjusting strength. None of these functions changes Blender state.
"""
from functools import cached_property

import numpy as np


def _read(items, name, dtype=np.int32, width=1):
    a = np.empty(len(items) * width, dtype)
    if a.size:
        items.foreach_get(name, a)
    return a.reshape(-1, width) if width > 1 else a


def _mesh(obj):
    if obj.type != "MESH" or obj.mode != "OBJECT" or obj.data.is_editmode:
        raise ValueError("请先在物体模式读取当前网格")
    return obj.data


def _attr(mesh, name, domain, kind, size, dtype):
    a = mesh.attributes.get(name)
    if a is None:
        return None
    if a.domain != domain or a.data_type != kind or len(a.data) != size:
        raise ValueError("网格属性类型或长度不符 " + name)
    return _read(a.data, "value", dtype)


def _component(size, pairs, seed):
    """Join adjacent polygons without a Python object per face or edge."""
    root = np.arange(size, dtype=np.int32)
    a, b = pairs.T
    while a.size:
        a, b = root[a], root[b]
        distinct = a != b
        a, b = a[distinct], b[distinct]
        if not a.size:
            break
        np.minimum.at(root, np.maximum(a, b), np.minimum(a, b))
        while True:
            shorter = root[root]
            if np.array_equal(shorter, root):
                break
            root = shorter
    return root == root[seed]


def _modifier_hidden(obj, *, skip=()):
    """Omitted base vertices for enabled vertex-group Mask modifiers."""
    hidden = None
    skip_set = set(skip) if skip else ()
    for mod in getattr(obj, "modifiers", ()):
        if (getattr(mod, "name", None) in skip_set or mod.type != "MASK" or not mod.show_viewport or
                mod.mode != "VERTEX_GROUP" or not mod.vertex_group or
                obj.vertex_groups.get(mod.vertex_group) is None):
            continue
        excluded = (_group_values(obj, [mod.vertex_group]) > mod.threshold) == mod.invert_vertex_group
        if hidden is None:
            hidden = excluded
        else:
            hidden |= excluded
    return hidden


class _Surface:
    def __init__(self, obj, use_mask, *, respect_modifiers=True, skip_modifiers=()):
        self.mesh = m = _mesh(obj)
        self.n, self.nf = len(m.vertices), len(m.polygons)
        self.hidden_faces = _read(m.polygons, "hide", bool)
        self.hidden = _read(m.vertices, "hide", bool)
        e = _read(m.edges, "hide", bool)
        if e.any():
            self.hidden[self.edges[e]] = True
        if self.hidden_faces.any():
            self.hidden |= self.members(self.hidden_faces)
        if respect_modifiers:
            omitted = _modifier_hidden(obj, skip=skip_modifiers)
            if omitted is not None and omitted.any():
                self.hidden |= omitted
                self.hidden_faces[self.owners[omitted[self.loops]]] = True
                # Don't flood or mirror onto a remnant without a visible face.
                self.hidden |= ~self.members(~self.hidden_faces)
        self.free = np.ones(self.n, dtype=float)
        if use_mask:
            mask = _attr(m, ".sculpt_mask", "POINT", "FLOAT", self.n, np.float32)
            if mask is not None:
                if not np.isfinite(mask).all():
                    raise ValueError("雕刻遮罩含无效值")
                if use_mask == "barrier":
                    self.free[mask >= 1.] = 0.
                else:
                    self.free -= np.clip(mask, 0., 1.)
        self.free[self.hidden] = 0.

    @cached_property
    def edges(self):
        return _read(self.mesh.edges, "vertices", width=2)

    @cached_property
    def loops(self):
        return _read(self.mesh.loops, "vertex_index")

    @cached_property
    def owners(self):
        return np.repeat(np.arange(self.nf, dtype=np.int32),
                         _read(self.mesh.polygons, "loop_total"))

    @cached_property
    def sets(self):
        return _attr(self.mesh, ".sculpt_face_set", "FACE", "INT", self.nf, np.int32)

    @cached_property
    def materials(self):
        return _read(self.mesh.polygons, "material_index")

    def members(self, faces):
        v = np.zeros(self.n, bool)
        v[self.loops[faces[self.owners]]] = True
        return v

    def flood(self, seed, spec):
        """Flood *faces* across shared edges, never proximity or point contacts."""
        mesh = self.mesh
        ne = len(mesh.edges)
        ids = _read(mesh.loops, "edge_index")
        # Only a shared manifold edge defines an unambiguous sheet transition.
        valid = np.bincount(ids, minlength=ne) == 2
        valid &= np.any(self.free[self.edges] > 0, axis=1)
        smart = spec["mode"] == "smart"
        if smart:
            if spec.get("stop_seams", True):
                valid &= ~_read(mesh.edges, "use_seam", bool)
            if spec.get("stop_sharp", True):
                valid &= ~_read(mesh.edges, "use_edge_sharp", bool)
            if spec.get("stop_crease", False):
                crease = _attr(mesh, "crease_edge", "EDGE", "FLOAT", ne, np.float32)
                if crease is not None:
                    valid &= crease <= 1e-6
        first = np.full(ne, self.nf, dtype=np.int32)
        last = np.full(ne, -1, dtype=np.int32)
        np.minimum.at(first, ids, self.owners)
        np.maximum.at(last, ids, self.owners)
        a, b = first[valid], last[valid]
        keep = ~(self.hidden_faces[a] | self.hidden_faces[b])
        if smart:
            if spec.get("stop_material", True):
                keep &= self.materials[a] == self.materials[b]
            if spec.get("stop_face_sets", True) and self.sets is not None:
                keep &= self.sets[a] == self.sets[b]
            angle = spec.get("angle", 45.)
            if type(angle) not in (int, float) or not 0 <= angle <= 180:
                raise ValueError("智能选取夹角须在 0 到 180 度之间")
            normals = _read(mesh.polygons, "normal", np.float32, 3)
            dot = np.einsum("ij,ij->i", normals[a], normals[b])
            keep &= dot >= np.cos(np.deg2rad(angle)) - 1.e-6
        return _component(self.nf, np.column_stack((a[keep], b[keep])), seed)


def protect(obj, *, use_mask=True, skip_modifiers=()):
    """Full lock only. Partial sculpt masks are applied by compute once."""
    return _Surface(obj, use_mask, skip_modifiers=skip_modifiers).free == 0


def _pairs(mesh):
    """Reciprocal local-X matches, declining coincident and ambiguous sheets.

    Exact mirrored coordinates take the fast vectorized path. For slightly
    asymmetric meshes, only accept mutual nearest matches within a fraction of
    the shortest adjacent edge at *both* ends. No scene-scale tolerance.
    """
    p = _read(mesh.vertices, "co", np.float32, 3)
    if not np.isfinite(p).all():
        raise ValueError("网格坐标含无效值")
    n = len(p)
    ids = np.arange(n, dtype=np.int32)
    mate = np.full(n, -1, dtype=np.int32)
    if not n:
        return mate
    edges = _read(mesh.edges, "vertices", width=2)
    degree = np.bincount(edges.ravel(), minlength=n)
    x, y, z = p.T
    order = np.lexsort((z, y, np.abs(x)))
    q = p[order].copy()
    q[:, 0] = np.abs(q[:, 0])
    split = np.r_[True, np.any(q[1:] != q[:-1], axis=1), True]
    centers = order[split[:-1] & split[1:]]
    centers = centers[x[centers] == 0]
    mate[centers] = centers
    twice = np.flatnonzero(split[:-2] & ~split[1:-1] & split[2:])
    a, b = order[twice], order[twice + 1]
    valid = (x[a] == -x[b]) & (x[a] != 0) & (degree[a] == degree[b])
    a, b = a[valid], b[valid]
    mate[a], mate[b] = b, a
    missing = np.flatnonzero(mate < 0)
    if not missing.size:
        return mate

    # Blender includes mathutils. In offline NumPy tests require exact pairs.
    try:
        from mathutils.kdtree import KDTree
    except ImportError:
        return mate
    tree = KDTree(n)
    for i, co in enumerate(p):
        tree.insert(co, i)
    tree.balance()
    length = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)
    radius = np.full(n, np.inf)
    np.minimum.at(radius, edges[:, 0], length)
    np.minimum.at(radius, edges[:, 1], length)
    proposed = mate.copy()
    for i in missing:
        if not degree[i] or x[i] == 0:
            continue
        near = tree.find_n((-x[i], y[i], z[i]), 2)
        _, j, d = near[0]
        if (mate[j] < 0 and degree[i] == degree[j] and x[i] * x[j] < 0 and
                d < min(radius[i], radius[j]) * .4 and
                len(near) == 2 and d * 2 < near[1][2]):
            proposed[i] = j
    paired = (proposed >= 0) & (proposed[proposed] == ids)
    mate[paired] = proposed[paired]
    return mate


def mirror_weights(obj, weights, *, pairs=None):
    """Mirror a raw falloff *before* multiplying by the final masked region."""
    mesh = _mesh(obj)
    w = np.asarray(weights, dtype=float)
    if w.shape != (len(mesh.vertices),) or not np.isfinite(w).all():
        raise ValueError("镜像影响范围与网格不符")
    result = w.copy()
    if w.size and w.min() != w.max():
        pair = _pairs(mesh) if pairs is None else pairs
        valid = pair >= 0
        result[valid] = np.maximum(w[valid], w[pair[valid]])
    return result


def _rings(w, edges, allowed, grow, feather):
    """Dilate or erode over mesh edges. Feather only inward, keeping a core."""
    a, b = edges.T
    for _ in range(abs(grow)):
        prev = w.copy()
        combine = np.maximum.at if grow > 0 else np.minimum.at
        combine(w, a, prev[b])
        combine(w, b, prev[a])
        w[~allowed] = 0.
        if np.array_equal(w, prev):
            break
    if feather:
        inside = w > 0.
        depth = inside.astype(float)
        for _ in range(feather):
            boundary = inside[a] != inside[b]
            if not boundary.any():
                depth[inside] = feather + 1
                break
            inside[a[boundary]] = False
            inside[b[boundary]] = False
            if not inside.any():
                break
            depth += inside
        t = depth / max(depth.max(initial=0.), 1.)
        w *= t * t * (3. - 2. * t)
    return w


def _group_values(obj, names, *, combine=False):
    groups = set()
    for name in names:
        group = obj.vertex_groups.get(name)
        if group is None:
            raise ValueError("找不到顶点组 " + name)
        groups.add(group.index)
    if combine:
        # Adjacent bones split one continuous anatomical region between them.
        return np.fromiter((min(1.,sum(g.weight for g in v.groups if g.group in groups))
                            for v in obj.data.vertices),dtype=float,count=len(obj.data.vertices))
    return np.fromiter((max((g.weight for g in v.groups if g.group in groups),
                            default=0.) for v in obj.data.vertices), dtype=float,
                       count=len(obj.data.vertices))


_FLAGS = {"selected", "mirror_x", "invert", "stop_sharp", "stop_seams", "stop_crease",
          "combine_groups", "stop_material", "stop_face_sets"}
_FIELDS = _FLAGS | {"mode", "materials", "groups", "face_sets", "seed_face",
                    "exclude_groups", "require_groups", "exclude_face_sets", "exclude_materials",
                    "angle", "grow", "feather"}


def compute(obj, spec, *, use_mask=True, pairs=None):
    """Return per-vertex mobility in [0,1], in original mesh order.

    Union within lists, intersect across filters. require_groups intersects
    additional vertex groups; exclude_groups / exclude_face_sets /
    exclude_materials subtract regions and stay blocked across mirror_x and
    grow unless inverted. An explicit grow may expand a face-set or material
    border. A linked/smart island stays a hard boundary. Inverting a mirrored
    selection inverts the union, not one side at a time. Visibility always
    wins. use_mask="barrier" blocks full masks during selection, leaving
    partial attenuation to the current mask at stroke time. use_mask=False
    ignores sculpt masks when editing the masks themselves.
    """
    if not isinstance(spec, dict) or set(spec) - _FIELDS:
        raise ValueError("无法识别的雕刻选区参数")
    for k in _FLAGS.intersection(spec):
        if type(spec[k]) is not bool:
            raise ValueError(k + " 必须是布尔值")
    for k in ("materials", "groups", "face_sets",
              "exclude_groups", "require_groups", "exclude_face_sets", "exclude_materials"):
        values = spec.get(k, [])
        is_group = k in ("groups", "exclude_groups", "require_groups")
        if not isinstance(values, (list, tuple)) or any(
                (not isinstance(x, str) or not x) if is_group
                else (type(x) is not int or x < 0) for x in values):
            raise ValueError("无效选区列表 " + k)
    mode = spec.get("mode", "all")
    if mode not in ("all", "linked", "smart", "face_set", "material"):
        raise ValueError("不支持的选区方式")
    grow, feather = spec.get("grow", 0), spec.get("feather", 0)
    if type(grow) is not int or type(feather) is not int or feather < 0:
        raise ValueError("扩收与柔化须用整数环，柔化不得为负")
    s = _Surface(obj, use_mask)
    allowed = s.free > 0
    faces = ~s.hidden_faces
    if mode != "all":
        seed = spec.get("seed_face")
        if type(seed) is not int or not 0 <= seed < s.nf or s.hidden_faces[seed]:
            raise ValueError("请在可见的原网格面上起笔")
        if mode in ("linked", "smart"):
            faces &= s.flood(seed, spec)
            if not spec.get("invert"):
                allowed &= s.members(faces)
        elif mode == "face_set":
            if s.sets is None:
                raise ValueError("当前网格没有雕刻面组")
            faces &= s.sets == s.sets[seed]
        elif mode == "material":
            faces &= s.materials == s.materials[seed]
    explicit = ~s.hidden_faces
    for name in ("face_sets", "materials"):
        ids = spec.get(name)
        if ids:
            attr = s.sets if name == "face_sets" else s.materials
            if attr is None or not np.isin(ids, attr).all():
                raise ValueError("找不到指定的面组或材质槽 " + name)
            explicit &= np.isin(attr, ids)
    for name, src_name in (("exclude_face_sets", "face_sets"), ("exclude_materials", "materials")):
        ids = spec.get(name)
        if ids:
            attr = s.sets if src_name == "face_sets" else s.materials
            if attr is None or not np.isin(ids, attr).all():
                raise ValueError("找不到指定的排除面组或材质槽 " + name)
            explicit &= ~np.isin(attr, ids)
    faces &= explicit
    selection = s.members(faces)
    if spec.get("selected"):
        selection &= (_read(s.mesh.vertices, "select", bool) |
                      s.members(_read(s.mesh.polygons, "select", bool) & faces))
    w = selection.astype(float)
    if spec.get("groups"):
        w *= _group_values(obj, spec["groups"], combine=spec.get("combine_groups",False))
    if spec.get("require_groups"):
        for gname in spec["require_groups"]:
            w *= _group_values(obj, [gname], combine=False)
    excluded_g = None
    if spec.get("exclude_groups"):
        excluded_g = _group_values(obj, spec["exclude_groups"], combine=True)
        w *= np.clip(1. - excluded_g, 0., 1.)
    w[~allowed] = 0.
    if spec.get("mirror_x"):
        w = mirror_weights(obj, w, pairs=pairs)
        if mode in ("linked", "smart") and not spec.get("invert"):
            allowed |= (w > 0) & (s.free > 0)
        if excluded_g is not None:
            w *= np.clip(1. - excluded_g, 0., 1.)
    if spec.get("invert"):
        w = 1. - w
        allowed &= s.members(~s.hidden_faces)
    if (spec.get("face_sets") or spec.get("materials") or
            spec.get("exclude_face_sets") or spec.get("exclude_materials")) and not spec.get("invert"):
        allowed &= s.members(explicit)
    if excluded_g is not None and not spec.get("invert"):
        allowed &= excluded_g < 1.
    w[~allowed] = 0.
    if grow or feather:
        w = _rings(w, s.edges, allowed, grow, feather)
    return np.clip(w * s.free, 0., 1.)
