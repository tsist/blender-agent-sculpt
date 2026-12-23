"""Agent Sculpt. Registration attaches only file lifecycle hooks."""

def register():
    import bpy
    from . import ui, brush_ui, workbench
    ui.register()
    try:
        brush_ui.register()
        for handlers,fn in workbench.hooks():
            if fn not in handlers:handlers.append(fn)
    except Exception:
        ui.unregister()
        raise


def unregister():
    import bpy
    from . import ui, brush_ui, workbench
    for handlers,fn in workbench.hooks():
        if fn in handlers:handlers.remove(fn)
    if workbench._current:
        workbench._current.before_save()
    brush_ui.unregister()
    workbench.forget()
    ui.unregister()
