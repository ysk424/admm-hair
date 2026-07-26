"""ADMM-Hair 3D View N-panel."""
from __future__ import annotations

import bpy
from bpy.types import Panel

from . import __version__, cache


def _label(layout, text: str, *, icon: str = "NONE") -> None:
    layout.label(text=text, icon=icon, translate=False)


def _prop(layout, settings, name: str, *, text: str | None = None) -> None:
    kwargs = {"translate": False}
    if text is not None:
        kwargs["text"] = text
    layout.prop(settings, name, **kwargs)


class ADMM_PT_main(Panel):
    bl_idname = "ADMM_PT_main"
    bl_label = "ADMM-Hair"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ADMM-Hair"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.admm_settings
        _label(layout, f"ADMM-Hair  v{__version__}")

        box = layout.box()
        _label(box, "Objects")
        for prop, op in (
            ("hair", "admm.pick_hair"),
            ("body", "admm.pick_body"),
            ("clothes", "admm.pick_clothes"),
        ):
            row = box.row(align=True)
            _prop(row, settings, prop, text=prop.title())
            row.operator(op, text="", icon="EYEDROPPER", translate=False)
            if prop == "clothes" and settings.clothes is not None:
                row.operator("admm.clear_clothes", text="", icon="X", translate=False)
        box.operator("admm.preflight", icon="CHECKMARK", translate=False)

        box = layout.box()
        _label(box, "Simulation Range")
        row = box.row(align=True)
        _prop(row, settings, "start_frame")
        _prop(row, settings, "end_frame")
        row = box.row(align=True)
        row.enabled = not settings.is_baking
        row.operator("admm.bake_simulation", icon="RENDER_ANIMATION", translate=False)
        cancel = row.row(align=True)
        cancel.enabled = settings.is_baking
        cancel.operator("admm.cancel_bake", icon="CANCEL", translate=False)
        box.operator("admm.clear_cache", icon="TRASH", translate=False)
        status, text, _count, _total = cache.cache_status(settings.hair, settings)
        icon = {"VALID": "CHECKMARK", "PARTIAL": "INFO", "STALE": "ERROR", "ERROR": "CANCEL"}.get(status, "RADIOBUT_OFF")
        _label(box, text, icon=icon)
        _label(box, settings.runtime_status)
        if settings.last_metrics:
            _label(box, settings.last_metrics)

        box = layout.box()
        _label(box, "Recipe")
        _prop(box, settings, "recipe_preset")
        row = box.row(align=True)
        row.operator("admm.apply_recipe", icon="CHECKMARK", translate=False)
        row.operator("admm.import_recipe", icon="IMPORT", translate=False)
        row.operator("admm.export_recipe", icon="EXPORT", translate=False)
        _prop(box, settings, "recipe_name")
        _prop(box, settings, "recipe_description")
        _label(box, "Recipes are parameter worlds. Export/import JSON freely.")

        box = layout.box()
        _label(box, "Dynamics")
        for name in ("linear_density_g_m", "gravity", "global_damping", "max_linear_velocity"):
            _prop(box, settings, name)

        box = layout.box()
        _label(box, "Stiffness")
        for name in ("joint_stiffness_exponent", "bend_stiffness_exponent", "bend_damping", "main_iterations"):
            _prop(box, settings, name)
        _prop(box, settings, "pinned_rods")
        _label(
            box,
            "Root: leading rods kinematic" if settings.pinned_rods else "Root: one hard endpoint joint",
            icon="LOCKED",
        )

        box = layout.box()
        _label(box, "Collision")
        _prop(box, settings, "collision_backend")
        for name in (
            "rod_radius_mm", "contact_margin_mm", "friction", "restitution",
            "contact_priority_passes",
        ):
            _prop(box, settings, name)
        if settings.collision_backend == "BONE_GUIDED_OPTIX":
            _prop(box, settings, "bone_sample_spacing_mm")
            _prop(box, settings, "bone_hysteresis_mm")
            _prop(box, settings, "collision_prediction_distance_mm")
            _label(box, "Predictive Body/Clothes: Armature-guided OptiX")
            _label(box, "Mesh Cache Clothes: shares Body guides")
        else:
            _label(box, "Body: closed / parity / mesh normal")
            _label(box, "Clothes: two-sided / mesh normal")

        box = layout.box()
        _label(box, "Substeps")
        for name in ("adaptive_substeps", "minimum_substeps", "maximum_substeps", "max_motion_per_substep_mm"):
            _prop(box, settings, name)

        box = layout.box()
        _label(box, "Advanced / Diagnostics")
        for name in (
            "inactive_rod_threshold_mm", "surface_feedback_iterations",
            "deterministic", "verbose_diagnostics",
        ):
            _prop(box, settings, name)
        _label(box, f"GPU: {settings.last_device}")
        _label(box, f"Native: {settings.last_native_version}")


_CLASSES = (ADMM_PT_main,)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
