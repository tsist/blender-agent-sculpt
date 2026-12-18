"""Read an additional evaluated display state without unlocking control vertices."""
import bpy
from agent_sculpt_workflow_addon import identity
from sculpt_cold import eval_state
from common import need


def mask_modifier(obj, label):
    need(isinstance(label, str) and label.strip(), "Expected an exact MASK modifier name")
    m = obj.modifiers.get(label)
    need(m and m.type == "MASK" and m.show_viewport, "Expected an enabled MASK: "+label)
    return m


def exposed(obj, name, normal, expected):
    modifier = mask_modifier(obj, name)
    try:
        modifier.show_viewport = False
        bpy.context.view_layer.update()
        alternate = eval_state(obj)
        need(alternate["vertices"] > normal["vertices"], "No additional surface exposed")
    finally:
        modifier.show_viewport = True
        bpy.context.view_layer.update()
    need(eval_state(obj) == normal, "Normal evaluated state was not restored")
    need(not identity.diff(expected, identity.snapshot(obj)), "Observation changed protected data")
    return alternate
