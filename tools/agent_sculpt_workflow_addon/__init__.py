"""Agent Sculpt. No global listeners, imports of bpy or local writes at import time."""

def register():
    from . import ui
    ui.register()


def unregister():
    from . import ui
    ui.unregister()
