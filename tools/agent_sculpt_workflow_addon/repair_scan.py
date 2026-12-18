"""Whole-mesh audit for versioned, local, triangle-only changes."""
import hashlib
import json

import bpy
import numpy as np

from . import identity
from .selection import _components, _read


def require(ok, reason):
    if not ok:
        raise ValueError("repair: " + reason)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf8")).hexdigest()


def block(arr):
    return hashlib.sha256(memoryview(np.ascontiguousarray(arr)).cast("B")).hexdigest()


def guard(obj):
    require(getattr(obj, "type", None) == "MESH" and not obj.is_evaluated and
            obj.mode == "OBJECT" and not obj.data.is_editmode, "original mesh in object mode required")
    m = obj.data
    require(not obj.library and not m.library and not obj.override_library and
            not m.override_library and m.users == 1 and len(obj.users_scene) == 1 and
            obj.users_scene[0] == bpy.context.scene, "isolate shared or linked data first")
    require(not (m.shape_keys or obj.vertex_groups or obj.modifiers or obj.parent or
                 obj.constraints or m.animation_data or obj.animation_data or
                 obj.use_dynamic_topology_sculpting), "rigged, animated or evaluated mesh needs separate handoff")
    require(not any(isinstance(dep, bpy.types.Object) and dep != obj
                    for dep in bpy.data.user_map(subset=[obj]).get(obj, ())),
            "dependent objects require a separate version")
    require(all(slot.link == "DATA" for slot in obj.material_slots), "object material overrides")
    require(len(m.polygons) > 0 and len(m.loops) == 3 * len(m.polygons),
            "only triangular surface meshes are supported")


def material_hash(m):
    rows = []
    for mat in m.materials:
        require(mat is not None and not mat.library and not mat.animation_data,
                "missing, linked or animated material")
        tree = mat.node_tree
        images = []
        if tree:
            require(not tree.animation_data, "animated material graph")
            for node in tree.nodes:
                require(node.type != 'GROUP', "nested material graph needs separate verification")
                image = getattr(node, "image", None)
                if image:
                    require(len(image.packed_files) and not image.library, "pack external textures first")
                    images.append([image.name, list(image.size), image.colorspace_settings.name,
                                   image.alpha_mode, [hashlib.sha256(f.packed_file.data).hexdigest()
                                                      for f in image.packed_files]])
        rows.append([mat.name, identity._props(mat), identity._custom(mat),
                     identity._tree(tree) if tree else None, images])
    return digest(rows)


_BUILTINS = {
    "position": ("POINT", "FLOAT_VECTOR"), ".edge_verts": ("EDGE", "INT32_2D"),
    ".corner_vert": ("CORNER", "INT"), ".corner_edge": ("CORNER", "INT"),
    ".select_vert": ("POINT", "BOOLEAN"), ".select_poly": ("FACE", "BOOLEAN"),
    ".select_edge": ("EDGE", "BOOLEAN"), "sharp_face": ("FACE", "BOOLEAN"),
    "sharp_edge": ("EDGE", "BOOLEAN"), "uv_seam": ("EDGE", "BOOLEAN"),
    "material_index": ("FACE", "INT"), "custom_normal": ("CORNER", "INT16_2D"),
}
_FORMATS = {"FLOAT_VECTOR": ("vector", np.float32, 3), "FLOAT2": ("vector", np.float32, 2),
            "BOOLEAN": ("value", bool, 1), "INT": ("value", np.int32, 1),
            "INT16_2D": ("value", np.int32, 2), "INT32_2D": ("value", np.int32, 2)}


def key(a, b, n):
    return np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)


def exact_topology(points, triangles, edges):
    """Count half-edge multiplicity and winding over exact source positions.
    No tolerance-based welding, including on other sheets in the same object.
    """
    n = len(points)
    _, first, reverse = np.unique(points, axis=0, return_index=True, return_inverse=True)
    weld = first[reverse.ravel()].astype(np.int32)
    physical = weld[triangles]
    a = physical.ravel()
    b = physical[:, [1, 2, 0]].ravel()
    k = key(a, b, n)
    order = k.argsort()
    sorted_k = k[order]
    starts = np.r_[0, np.flatnonzero(sorted_k[:-1] != sorted_k[1:]) + 1]
    count = np.diff(np.r_[starts, len(k)])
    single = order[starts[count == 1]]
    multi = sorted_k[starts[count > 2]]
    forward = (a < b)[order]
    two = starts[count == 2]
    wrong = sorted_k[two[forward[two] == forward[two + 1]]]
    zero = int(np.count_nonzero(a == b))
    del k, sorted_k, order, starts, forward, two, physical, a, b
    roots = _components(n, weld[edges])
    components = int(np.count_nonzero(roots[first] == first))
    return weld, single, multi, wrong, dict(
        geometric_points=len(first), geometric_edges=len(count), boundary=len(single),
        multi=len(multi), winding_conflicts=len(wrong), collapsed_edges=zero,
        multi_sha256=block(np.column_stack(divmod(multi, n)).ravel()),
        winding_sha256=block(np.column_stack(divmod(wrong, n)).ravel()),
        geometric_components=components)


class Scan:
    """A transient NumPy view of the stored source, plus a serializable digest."""

    def __init__(self, obj, mesh=None):
        m = self.mesh = mesh if mesh is not None else obj.data
        self.n, self.ne, self.nf = len(m.vertices), len(m.edges), len(m.polygons)
        self.linear = np.asarray(obj.matrix_world)[:3, :3] * bpy.context.scene.unit_settings.scale_length * 1000.
        require(np.isfinite(self.linear).all() and np.linalg.matrix_rank(self.linear) == 3,
                "invalid world transform")
        self.uv = [u.name for u in m.uv_layers]
        require(not set(self.uv).intersection(_BUILTINS), "ambiguous UV name")
        self.buffers = {}
        self.domains = {}
        for attr in m.attributes:
            expected = ("CORNER", "FLOAT2") if attr.name in self.uv else _BUILTINS.get(attr.name)
            require(expected == (attr.domain, attr.data_type), "unsupported attribute " + attr.name)
            data = _read(attr.data, *_FORMATS[attr.data_type])
            if data.dtype.kind == "f":
                require(np.isfinite(data).all(), "non-finite attribute " + attr.name)
            self.buffers[attr.name] = data
            self.domains[attr.name] = attr.domain
        self.p = self.buffers["position"]
        self.e = self.buffers[".edge_verts"]
        self.t = self.buffers[".corner_vert"].reshape(-1, 3)
        self.ei = self.buffers[".corner_edge"].reshape(-1, 3)
        self.mat = _read(m.polygons, "material_index")
        self.smooth = _read(m.polygons, "use_smooth", bool)
        self.normals = _read(m.corner_normals, "vector", np.float32, 3)
        require(np.isfinite(self.normals).all(), "non-finite corner normals")
        require(self.mat.min() >= 0 and self.mat.max() < max(1, len(m.materials)), "invalid material index")
        require(np.array_equal(_read(m.polygons, "loop_start"), np.arange(self.nf) * 3)
                and (self.t >= 0).all() and self.t.max() < self.n and (self.ei >= 0).all()
                and self.ei.max() < self.ne and (self.e >= 0).all() and self.e.max() < self.n,
                "invalid index buffer or non-triangular mesh")
        self.incidence = np.bincount(self.ei.ravel(), minlength=self.ne)
        zero_area = 0
        for offset in range(0, self.nf, 131072):
            group = slice(offset, offset + 131072)
            tr = self.t[group]
            ends = self.e[self.ei[group]]
            require(np.array_equal(key(ends[:, :, 0], ends[:, :, 1], self.n),
                                   key(tr, tr[:, [1, 2, 0]], self.n)), "inconsistent loop edges")
            co = self.p[tr].astype(float)
            area = np.cross(co[:, 1] - co[:, 0], co[:, 2] - co[:, 0])
            zero_area += int(np.count_nonzero(~area.any(axis=1)))
        self.w, self.boundary, self.multi, self.wrong, topo = exact_topology(self.p, self.t, self.e)
        self.state = dict(vertices=self.n, edges=self.ne, faces=self.nf, **topo,
                          raw_components=int(np.count_nonzero(_components(self.n, self.e) == np.arange(self.n))),
                          raw_boundary=int((self.incidence == 1).sum()), loose_edges=int((self.incidence == 0).sum()),
                          zero_area=zero_area, custom_normals=bool(m.has_custom_normals),
                          active_uv=m.uv_layers.active_index, uv=[[x.name, x.active_render, x.active_clone]
                                                                  for x in m.uv_layers],
                          matrix=np.asarray(obj.matrix_world).tolist(), name=obj.name,
                          scale_length=bpy.context.scene.unit_settings.scale_length,
                          material_sha256=material_hash(m), material_slots=[mat.name for mat in m.materials],
                          attributes={k:block(v) for k, v in self.buffers.items()},
                          material_index_sha256=block(self.mat), smooth_sha256=block(self.smooth),
                          mesh_properties_sha256=digest(identity._custom(m)),
                          object_properties_sha256=digest(identity._custom(obj)))
        self.state["fingerprint"] = digest(self.state)

    def coords(self, ids):
        return self.p[ids].astype(float) @ self.linear.T

    def normals_at(self, ids):
        p = self.coords(self.t[ids])
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        length = np.linalg.norm(n, axis=1)
        require(np.all(length > 1.e-14), "degenerate neighboring face")
        return n / length[:, None]


def proximity(scan, patches, clearance, *, replaced=(), current=()):
    """Thin-layer clearance for separate faces and exact crossing tests around shared vertices."""
    from .coverage import incident_contact
    near = adjacent = 0
    for ordinal, patch in enumerate(patches):
        tri = scan.coords(patch)
        minimum = tri.min(axis=0) - clearance
        maximum = tri.max(axis=0) + clearance
        possible = []
        for start in range(0, scan.nf, 131072):
            faces = scan.t[start:start+131072]
            pts = scan.coords(faces)
            keep = ((pts.max(axis=1) >= minimum) & (pts.min(axis=1) <= maximum)).all(axis=1)
            possible.append(start + np.flatnonzero(keep))
        candidates = np.concatenate(possible)
        if len(replaced):
            candidates = candidates[~np.isin(candidates, replaced)]
        if len(current):
            require(np.array_equal(scan.t[current[ordinal]], patch), "patch identity changed")
            candidates = candidates[candidates != current[ordinal]]
        common = np.isin(scan.w[scan.t[candidates]], scan.w[patch]).sum(axis=1)
        require(int(np.count_nonzero(common)) <= 4096, "excessive patch fan")
        for face, count in zip(candidates[common > 0], common[common > 0]):
            pts = scan.p[np.array([patch, scan.t[face]])]
            require(incident_contact(pts, int(count)) is False,
                    f"overlapping or degenerate incident triangle at face {face}")
            adjacent += 1
        candidates = candidates[common == 0]
        require(len(candidates) <= 4096, "too many overlapping layers for a local patch")
        near += len(candidates)
        x = np.roll(tri, -1, axis=0) - tri
        nx = np.cross(x[0], x[1])
        for face in candidates:
            other = scan.coords(scan.t[face])
            y = np.roll(other, -1, axis=0) - other
            ny = np.cross(y[0], y[1])
            axes = np.vstack((nx, ny, np.cross(x[:, None], y).reshape(-1, 3),
                              np.cross(x, nx), np.cross(y, ny)))
            lengths = np.linalg.norm(axes, axis=1)
            valid = lengths > 1.e-18
            axes = axes[valid] / lengths[valid, None]
            a, b = axes @ tri.T, axes @ other.T
            separated = ((a.min(axis=1) > b.max(axis=1) + clearance) |
                         (b.min(axis=1) > a.max(axis=1) + clearance))
            require(separated.any(), f"nearby or intersecting layer at face {face}")
    return dict(full_mesh_faces=scan.nf, nonincident_candidates=near, clearance_mm=clearance,
                incident_candidates=adjacent, excluded="common point or edge only, plus replaced patch itself")
