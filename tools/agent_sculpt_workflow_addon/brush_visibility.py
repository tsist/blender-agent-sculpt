"""Full-scene orthographic visibility guards for a native control-cage stroke."""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import core


def _require(ok, reason):
    if not ok:
        raise ValueError("Native brush not accepted: " + reason)


class Visibility:
    """Check the original evaluated scene and the cage immediately before this stroke.

    Keep the original visible in the scene. If earlier strokes changed this cage,
    also cast against every triangle at its current coordinates, never just the
    cropped patch sent to the native worker.
    """

    def __init__(self, obj, world, faces, stroke):
        self.scene = bpy.context.scene
        self.dg = bpy.context.evaluated_depsgraph_get()
        self.obj = obj
        self.mesh = mesh = obj.data
        self.world = world
        self.unit = core.millimeters()
        self.faces = set(faces.tolist())
        self.radius = float(stroke["radius_mm"])
        normal = np.array(stroke["normal"], float)
        _require(self.radius > 0 and np.linalg.norm(normal) >= 1.e-8, "INVALID_VIEW")
        self.view = normal / np.linalg.norm(normal)
        self.n = Vector(self.view)
        self.path = np.array(stroke["trajectory_mm"], float)
        self.center = (self.path.min(0) + self.path.max(0)) * .5
        _require(obj.visible_get(), "MISS_OR_OCCLUDED: hidden target")
        ev = obj.evaluated_get(self.dg)
        base = core.coords(mesh.vertices)
        _require(np.array_equal(base, core.coords(ev.data.vertices)) and
                 np.array_equal(core.read(mesh.polygons, "loop_total"), core.read(ev.data.polygons, "loop_total")) and
                 np.array_equal(core.read(mesh.loops, "vertex_index"), core.read(ev.data.loops, "vertex_index")),
                 "UNMAPPED_EVALUATED_CAGE")
        # A fixed ray offset (even a few radii) could start behind the blocker.
        # Include each evaluated instance's transformed bounds, not just the target's.
        matrix = np.array(obj.matrix_world, float) * self.unit
        self.original = base.astype(float) @ matrix[:3, :3].T + matrix[:3, 3]
        depth = float((self.original @ self.view).max())
        self.external = []
        for instance in self.dg.object_instances:
            ob = instance.object
            if ob.type in {"MESH", "CURVE", "SURFACE", "FONT", "META", "VOLUME", "POINTCLOUD", "CURVES"}:
                mat = np.array(instance.matrix_world, float)
                corners = np.array(ob.bound_box) @ mat[:3, :3].T + mat[:3, 3]
                _require(np.isfinite(corners).all(), "INVALID_INSTANCE_BOUNDS")
                depth = max(depth, float((corners @ self.view).max()) * self.unit)
                if instance.is_instance or ob.original != obj:
                    box = corners * self.unit
                    self.external.append((box.min(0), box.max(0)))
        self.depth = depth + max(2 * self.radius, 1.e-5 * abs(depth))
        self.tree = None
        if not np.array_equal(self.original, world):
            # There is no safe one-to-one map for a re-tessellated n-gon.
            _require(0 < len(mesh.loop_triangles) <= 300000 and
                     np.all(core.read(mesh.polygons, "loop_total") <= 4),
                     "CURRENT_CAGE_BUDGET: split the native stroke into a separate layer")
            local = (world - self.center) / self.radius
            _require(np.max(np.abs(local)) < 50000, "CURRENT_CAGE_PRECISION")
            self.tree = BVHTree.FromPolygons(local.tolist(),
                core.read(mesh.loop_triangles, "vertices", 3).tolist(), all_triangles=True)
            self.fids = core.read(mesh.loop_triangles, "polygon_index")
            self.top = float((local @ self.view).max()) + 2.
        self.evidence = dict(trajectory=[], vertices_checked=0, current_cage=(
            "full_current_triangles" if self.tree else "identical_evaluated_scene"))

    def _hit(self, point, vertex=None):
        # A moved vertex must be the visible vertex of its *own* face. A
        # trajectory may fall inside a face, with the same tolerance as the GUI.
        def permitted(fid, offset, facing):
            if fid not in self.faces or self.mesh.polygons[fid].hide:
                return False
            if vertex is not None:
                return vertex in self.mesh.polygons[fid].vertices and offset <= .0002 and facing > .05
            return offset <= .05 and facing > .05

        orig = self.original[vertex] if vertex is not None else point
        origin = (orig + self.view * (self.depth - orig @ self.view)) / self.unit
        hit, p, normal, fid, ob, matrix = self.scene.ray_cast(self.dg, Vector(origin), -self.n)
        offset = float(np.linalg.norm(np.array(p) * self.unit - orig) / self.radius)
        _require(hit and ob == self.obj and np.array_equal(np.array(matrix), np.array(self.obj.matrix_world)) and
                 permitted(fid, offset, normal.dot(self.n)), "MISS_OR_OCCLUDED: scene first hit")
        current_face = fid
        if self.tree:
            local = (point - self.center) / self.radius
            origin = local + self.view * (self.top - local @ self.view)
            p, normal, tri, _ = self.tree.ray_cast(Vector(origin), -self.n)
            _require(tri is not None, "MISS_OR_OCCLUDED: current cage miss")
            current_face = int(self.fids[tri])
            _require(permitted(current_face, float(np.linalg.norm(np.array(p) - local)), normal.dot(self.n)),
                     "MISS_OR_OCCLUDED: current cage first hit")
            # A prior stroke may move a point behind a different object, even
            # one hidden by the old target. Its moved scene does not exist in
            # the depsgraph. Conservatively reject intervening instance bounds.
            start = self.center + self.radius * np.array(p)
            for minimum, maximum in self.external:
                moving = self.view != 0
                if np.any(~moving & ((start < minimum) | (start > maximum))):
                    continue
                a = (minimum[moving] - start[moving]) / self.view[moving]
                b = (maximum[moving] - start[moving]) / self.view[moving]
                _require(np.minimum(a, b).max(initial=0.) > np.maximum(a, b).min(),
                         "MISS_OR_OCCLUDED: current cage external bounds")
        if vertex is None:
            self.evidence["trajectory"].append(dict(scene_face=fid, current_face=current_face, offset_radii=offset))
        else:
            self.evidence["vertices_checked"] += 1

    def path_check(self):
        for p in self.path:
            self._hit(p)

    def check_vertex(self, index):
        self._hit(self.world[index], index)
