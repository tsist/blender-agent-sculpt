"""Create the smoke test input in a factory-startup Blender process."""
from pathlib import Path
import sys


def grid(height=0.0):
    """Nine vertices in metres. Only the centre can change height."""
    return [(x * .01, y * .01, height if x == y == 0 else 0.0)
            for y in (-1, 0, 1) for x in (-1, 0, 1)]


if __name__ == "__main__":
    import bpy

    path = Path(sys.argv[sys.argv.index("--") + 1])
    if path.exists() or path.is_symlink() or not bpy.app.background:
        raise RuntimeError("Expected a new file and a background Blender process")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    mesh = bpy.data.meshes.new("GridMesh")
    mesh.from_pydata(grid(), [], [(i, i+1, i+4, i+3) for i in (0, 1, 3, 4)])
    mesh.update()
    scene.collection.objects.link(bpy.data.objects.new("Grid", mesh))
    bpy.context.view_layer.update()
    if bpy.ops.wm.save_as_mainfile(filepath=str(path)) != {"FINISHED"}:
        raise RuntimeError("Failed to write the synthetic grid")
