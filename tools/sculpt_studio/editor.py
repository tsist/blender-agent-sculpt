"""One immutable cage and query cache per version. Evaluated change is checked before saving."""
from common import FileGuard, key, need
from agent_sculpt_batch import adapter, edition
from agent_sculpt_workflow_addon import core, coverage
import numpy as np
from sculpt_workflow import open_source
from sculpt_cold import eval_state
from edges import Engine
from sculpt_studio.inspection import exposed, mask_modifier


class Editor:
    def __init__(self, source, name, version, loaded=False):
        if not loaded:
            with FileGuard(source["file"]) as guard:
                need(guard.sha256() == source["expected_sha256"], "Source changed")
                open_source(source)
        self.obj = core.target(name)
        self.snapshot = core.snapshot(self.obj)
        blocked = adapter.blockers(self.obj, self.snapshot)
        need(not blocked, "Unsupported neutral cage: " + str(blocked))
        self.cage = adapter.cage_from(self.obj)
        self.initial = core.coords(self.obj.data.vertices)
        self.version = version
        self.cache = {}
        self.engine = self.config = self.last = None

    def query(self, spec):
        h = key(spec)
        hit = h in self.cache
        if not hit:
            if len(self.cache) >= 4:
                self.cache.pop(next(iter(self.cache)))
            self.cache[h] = adapter.query(self.cage, spec)
        return dict(snapshot=self.snapshot, cached=hit, **self.cache[h])

    def predict(self, body):
        need(set(body)-{"observe_mask","adapt"} == {"config","steps"}, "Expected config and ordered steps")
        if "adapt" in body:
            need(isinstance(body["adapt"], dict), "Expected explicit adaptation options")
        if "observe_mask" in body:
            mask_modifier(self.obj, body["observe_mask"])
        fingerprint = key(body)
        if self.last and self.last[0] == fingerprint:
            return self.last[1], True
        cfg = body["config"]
        if self.config != key(cfg):
            self.engine = Engine(self.cage, cfg)
            self.config = key(cfg)
        delta, permit, plan = self.engine.solve(body["steps"], adapt=body.get("adapt"))
        points, actual = adapter.quantize(self.cage, self.initial, delta)
        signature = key([self.version, body, edition._sha(points)])
        pred = signature, points, actual, delta, permit, plan
        assessment = edition._assessment(self.obj, self.cage, self.initial, pred, plan, False)
        if assessment["ready"]:
            self.last = fingerprint, assessment, points
        return assessment, False

    def restore(self, draft):
        if draft:
            need(self.version == draft["version"], "Invalid speculative base")
            info, _ = self.predict(draft["body"])
            need(info.get("signature") == draft["signature"], "Draft does not reproduce")

    def apply(self, draft):
        self.restore(draft)
        _, info, points = self.last
        before = eval_state(self.obj)
        need(before["vertices"], "Empty evaluated surface")
        name = draft["body"].get("observe_mask")
        observation = None
        if name:
            observation = dict(name=name, before=exposed(self.obj, name, before, self.snapshot["identity"]))
        mesh = self.obj.data
        original = core.read(mesh.loop_triangles, "vertices", 3)
        expected = adapter.set_positions(self.obj, points, self.snapshot["identity"])
        # Concave quads can switch diagonals. Recheck only if affected loops changed.
        mesh.calc_loop_triangles()
        final = core.read(mesh.loop_triangles, "vertices", 3)
        need(original.shape == final.shape, "Unexpected triangle count")
        touched = self.cage.mark(np.asarray(info["coverage"]["moved"], int))
        changed = (original != final).any(1) & (touched[original].any(1) | touched[final].any(1))
        if changed.any():
            check = coverage.compare(mesh, self.initial, points, info["plan"]["allowed"],
                                     self.obj.matrix_world, mm_per_unit=core.millimeters())
            problems = {k:check[k] for k in ("outside", "flips", "degenerate", "new_intersections",
                                             "split_seams", "incomplete_reasons") if check[k]}
            need(check["complete"] and not problems,
                 f"Final triangulation rejected: {problems}, triangles {check['flip_sample'][:8]}")
        after = eval_state(self.obj)
        need(after["witness"] == before["witness"] and after["topology"] == before["topology"],
             "Evaluated topology, material or UV changed")
        if name:
            extra = exposed(self.obj, name, after, expected)
            base = observation["before"]
            need(extra["witness"] == base["witness"] and extra["topology"] == base["topology"],
                 "Exposed topology, material or UV changed")
            need(extra["position"] != base["position"], "No exposed evaluated surface change")
            observation["after"] = extra
        else:
            need(after["position"] != before["position"], "No visible evaluated surface change")
        need(expected["hashes"]["position"] == info["geometry_sha256"], "Control coordinates differ")
        need(mesh.use_mirror_x, "Edit X mirror not enabled")
        return dict(expected=expected, evaluated=after, evaluated_before=before, context=core.context(),
                    edit_mirror_x=bool(mesh.use_mirror_x),
                    changed_triangles_checked=int(changed.sum()), observation=observation)
