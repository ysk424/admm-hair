"""ADMM-Hair Blender Extension registration and operators."""
from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
    PointerProperty, StringProperty,
)
from bpy.types import Object, Operator, PropertyGroup
from bpy_extras.io_utils import ExportHelper, ImportHelper

from . import blender_io, cache, recipe, simulation


__version__ = "0.1.0"
_ACTIVE_CONTROLLER: simulation.BakeController | None = None
_ACTIVE_OPERATOR = None


def _poll_curves(_self, obj) -> bool:
    return obj is not None and obj.type == "CURVES"


def _poll_mesh(_self, obj) -> bool:
    return obj is not None and obj.type == "MESH"


def _bundled_recipe_items(_self, _context):
    items = recipe.bundled_recipe_enum_items()
    # Blender requires a fresh tuple of items for dynamic enums.
    return [(item_id, label, desc) for item_id, label, desc in items]


class ADMMSettings(PropertyGroup):
    hair: PointerProperty(name="Hair", description="Tokoya Curves object to simulate", type=Object, poll=_poll_curves)
    body: PointerProperty(name="Body", description="Animated closed one-sided Body collider", type=Object, poll=_poll_mesh)
    clothes: PointerProperty(name="Clothes", description="Optional animated two-sided Clothes collider", type=Object, poll=_poll_mesh)

    start_frame: IntProperty(name="Start Frame", default=1, min=-1048574, max=1048574)
    end_frame: IntProperty(name="End Frame", default=250, min=-1048574, max=1048574)

    recipe_preset: EnumProperty(
        name="Recipe",
        description="Bundled simulation recipe (parameter set)",
        items=_bundled_recipe_items,
    )
    recipe_name: StringProperty(
        name="Recipe Name",
        description="Name written into exported recipe JSON",
        default="custom",
    )
    recipe_description: StringProperty(
        name="Recipe Description",
        description="Optional description written into exported recipe JSON",
        default="",
    )

    linear_density_g_m: FloatProperty(name="Linear Density (g/m)", default=10.0, min=0.001, max=10000.0)
    gravity: FloatVectorProperty(name="Gravity (m/s²)", size=3, default=(0.0, 0.0, -9.81), subtype="ACCELERATION")
    global_damping: FloatProperty(
        name="Global Damping",
        default=0.05,
        min=0.0,
        max=100.0,
        description="Velocity damping coefficient applied each substep as 1/(1+damping*dt)",
    )
    max_linear_velocity: FloatProperty(name="Max Linear Velocity (m/s)", default=2.0, min=0.01, max=1000.0)

    joint_stiffness_exponent: FloatProperty(
        name="Stretch Stiffness 10^N (N/m)", default=6.0, min=-2.0, max=12.0,
        description="Particle-chain ADMM stretch stiffness; 6 means 1,000,000 N/m",
    )
    bend_stiffness_exponent: FloatProperty(
        name="Bend Stiffness 10^N (N·m/rad)", default=-3.0, min=-12.0, max=6.0,
        description="Physical ADMM bend stiffness exponent; -3 means 0.001 N·m/rad",
    )
    bend_damping: FloatProperty(
        name="Bend Damping",
        default=0.10,
        min=0.0,
        max=100.0,
        description="Bend-chord relative-velocity damping added inside the ADMM bend constraint",
    )
    main_iterations: IntProperty(name="Main Iterations", default=8, min=1, max=64)
    pinned_rods: IntProperty(
        name="Pinned Segments", default=2, min=0, max=16,
        description=(
            "Leading segment count whose particle points are driven directly from Curves. "
            "Zero uses one contact-yielding root target"
        ),
    )

    rod_radius_mm: FloatProperty(name="Hair Radius (mm)", default=0.8, min=0.001, max=100.0)
    contact_margin_mm: FloatProperty(name="Contact Margin (mm)", default=2.2, min=0.0, max=100.0)
    friction: FloatProperty(name="Friction", default=0.10, min=0.0, max=1.0)
    restitution: FloatProperty(name="Restitution", default=0.0, min=0.0, max=1.0)
    contact_priority_passes: IntProperty(
        name="Contact Coupling Passes", default=2, min=1, max=32,
        description="Alternating stretch/bend/contact passes used to converge a safe candidate pose",
    )
    collision_backend: EnumProperty(
        name="Collision Backend",
        items=(
            ("BONE_GUIDED_OPTIX", "Bone-Guided OptiX", "Armature-guided OptiX ray projection"),
            ("LEGACY_BVH", "Reference CUDA Triangles", "Slow non-OptiX comparison backend"),
        ),
        default="BONE_GUIDED_OPTIX",
    )
    bone_sample_spacing_mm: FloatProperty(
        name="BGRP Sample Spacing (mm)", default=10.0, min=0.1, max=100.0,
        description="Maximum spacing between BGRP queries along each particle segment",
    )
    bone_hysteresis_mm: FloatProperty(
        name="Bone Hysteresis (mm)", default=10.0, min=0.0, max=100.0,
        description="Distance advantage required before a sample changes its guide bone",
    )
    collision_prediction_distance_mm: FloatProperty(
        name="Prediction Band (mm)", default=10.0, min=0.1, max=100.0,
        description="Surface distance at which speculative BGRP contacts become active",
    )

    adaptive_substeps: BoolProperty(name="Adaptive Substeps", default=True)
    minimum_substeps: IntProperty(name="Minimum Substeps", default=4, min=1, max=256)
    maximum_substeps: IntProperty(name="Maximum Substeps", default=64, min=1, max=1024)
    max_motion_per_substep_mm: FloatProperty(
        name="Max Relative Motion/Substep (mm)", default=2.0, min=0.01, max=1000.0,
        description="Combined estimated hair and collider travel; internally limited to half the prediction band",
    )

    inactive_rod_threshold_mm: FloatProperty(name="Inactive Rod Threshold (mm)", default=0.1, min=0.0, max=10.0)
    surface_feedback_iterations: IntProperty(name="Surface Feedback Iterations", default=4, min=1, max=16)
    deterministic: BoolProperty(name="Deterministic Mode", default=True)
    verbose_diagnostics: BoolProperty(name="Verbose Diagnostics", default=False)

    is_baking: BoolProperty(name="Baking", default=False, options={"SKIP_SAVE"})
    runtime_status: StringProperty(name="Status", default="Ready", options={"SKIP_SAVE"})
    last_device: StringProperty(name="GPU", default="Not checked", options={"SKIP_SAVE"})
    last_native_version: StringProperty(name="Native", default="Not loaded", options={"SKIP_SAVE"})
    last_metrics: StringProperty(name="Metrics", default="", options={"SKIP_SAVE"})


class _PickObjectBase(Operator):
    bl_options = {"INTERNAL"}
    target_property = ""
    required_type = ""

    def execute(self, context):
        active = context.active_object
        if active is None or active.type != self.required_type:
            self.report({"ERROR"}, f"Active object must be {self.required_type}")
            return {"CANCELLED"}
        setattr(context.scene.admm_settings, self.target_property, active)
        return {"FINISHED"}


class ADMM_OT_pick_hair(_PickObjectBase):
    bl_idname = "admm.pick_hair"
    bl_label = "Use Active as Hair"
    target_property = "hair"
    required_type = "CURVES"


class ADMM_OT_pick_body(_PickObjectBase):
    bl_idname = "admm.pick_body"
    bl_label = "Use Active as Body"
    target_property = "body"
    required_type = "MESH"


class ADMM_OT_pick_clothes(_PickObjectBase):
    bl_idname = "admm.pick_clothes"
    bl_label = "Use Active as Clothes"
    target_property = "clothes"
    required_type = "MESH"


class ADMM_OT_clear_clothes(Operator):
    bl_idname = "admm.clear_clothes"
    bl_label = "Clear Clothes"

    def execute(self, context):
        context.scene.admm_settings.clothes = None
        return {"FINISHED"}


class ADMM_OT_preflight(Operator):
    bl_idname = "admm.preflight"
    bl_label = "Validate Setup"
    bl_description = "Validate selected objects and the CUDA native module"

    def execute(self, context):
        settings = context.scene.admm_settings
        try:
            blender_io.validate_objects(settings.hair, settings.body, settings.clothes)
            info = simulation.check_native_ready(settings)
            settings.last_device = str(info.get("name", "CUDA"))
            settings.last_native_version = str(info.get("native_version", simulation.NATIVE_MODULE_NAME))
            offsets = blender_io.curve_offsets(settings.hair)
            rods = int(offsets[-1] - len(offsets) + 1)
            body_sample = blender_io.extract_mesh(settings.body)
            body_topology = blender_io.mesh_topology_diagnostics(body_sample)
            guide_text = ""
            if settings.collision_backend == "BONE_GUIDED_OPTIX":
                body_guides = blender_io.extract_deform_bones(settings.body)
                guide_text = f", Body guides {len(body_guides.names)}"
            clothes_text = ""
            if settings.clothes is not None:
                clothes_topology = blender_io.mesh_topology_diagnostics(blender_io.extract_mesh(settings.clothes))
                clothes_text = f", Clothes boundary {clothes_topology['boundary_edges']}"
                if settings.collision_backend == "BONE_GUIDED_OPTIX":
                    clothes_guides = blender_io.extract_deform_bones(
                        settings.clothes, cache_fallback=settings.body,
                    )
                    shared = (
                        " (Body shared)"
                        if settings.clothes.find_armature() is None
                        and blender_io.has_mesh_cache_modifier(settings.clothes)
                        else ""
                    )
                    guide_text += f", Clothes guides {len(clothes_guides.names)}{shared}"
            settings.runtime_status = f"Ready: {len(offsets)-1} strands, {rods} candidate rods"
            settings.last_metrics = (
                f"Body boundary {body_topology['boundary_edges']}, "
                f"non-manifold {body_topology['non_manifold_edges']}, "
                f"degenerate {body_topology['degenerate_triangles']}{clothes_text}{guide_text}"
            )
            self.report({"INFO"}, settings.runtime_status)
            return {"FINISHED"}
        except Exception as exc:
            settings.runtime_status = f"Error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class ADMM_OT_bake(Operator):
    bl_idname = "admm.bake_simulation"
    bl_label = "Bake Simulation"
    bl_description = "Calculate a persistent ADMM frame cache over Start through End"

    _timer = None
    _generator = None
    _controller = None

    def invoke(self, context, _event):
        global _ACTIVE_CONTROLLER, _ACTIVE_OPERATOR
        settings = context.scene.admm_settings
        if settings.is_baking or _ACTIVE_CONTROLLER is not None:
            self.report({"WARNING"}, "An ADMM bake is already running")
            return {"CANCELLED"}
        try:
            blender_io.validate_objects(settings.hair, settings.body, settings.clothes)
            if settings.start_frame > settings.end_frame:
                raise ValueError("Start Frame must not exceed End Frame")
            if settings.minimum_substeps > settings.maximum_substeps:
                raise ValueError("Minimum Substeps must not exceed Maximum Substeps")
            simulation.check_native_ready(settings)
        except Exception as exc:
            settings.runtime_status = f"Error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self._controller = simulation.BakeController()
        _ACTIVE_CONTROLLER = self._controller
        _ACTIVE_OPERATOR = self
        self._generator = simulation.bake_generator(context, settings, self._controller)
        self._timer = context.window_manager.event_timer_add(0.01, window=context.window)
        context.window_manager.modal_handler_add(self)
        settings.is_baking = True
        settings.runtime_status = "Starting CUDA bake…"
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            self._controller.cancel()
            context.scene.admm_settings.runtime_status = "Cancelling after current frame…"
            return {"RUNNING_MODAL"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            progress = next(self._generator)
            settings = context.scene.admm_settings
            settings.runtime_status = progress.message
            settings.last_device = progress.device
            settings.last_native_version = progress.native_version
            query_text = (
                f" | OptiX queries {progress.diagnostics.bone_guided_query_count}"
                if progress.diagnostics.bone_guided_query_count else ""
            )
            settings.last_metrics = (
                f"penetration {progress.diagnostics.max_penetration*1000.0:.3f} mm | "
                f"joint gap {progress.diagnostics.max_joint_gap*1000.0:.3f} mm{query_text}"
            )
            return {"RUNNING_MODAL"}
        except StopIteration:
            cancelled = bool(self._controller.cancelled)
            self._finish(context)
            context.scene.admm_settings.runtime_status = "Bake cancelled; partial cache kept" if cancelled else "Bake complete"
            return {"CANCELLED" if cancelled else "FINISHED"}
        except Exception as exc:
            self._finish(context)
            context.scene.admm_settings.runtime_status = f"Bake error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

    def _finish(self, context):
        global _ACTIVE_CONTROLLER, _ACTIVE_OPERATOR
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._generator is not None:
            try:
                self._generator.close()
            except Exception:
                pass
            self._generator = None
        context.scene.admm_settings.is_baking = False
        _ACTIVE_CONTROLLER = None
        if _ACTIVE_OPERATOR is self:
            _ACTIVE_OPERATOR = None

    def cancel(self, context):
        if self._controller is not None:
            self._controller.cancel()
        self._finish(context)


class ADMM_OT_cancel_bake(Operator):
    bl_idname = "admm.cancel_bake"
    bl_label = "Cancel"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.admm_settings.is_baking)

    def execute(self, context):
        if _ACTIVE_CONTROLLER is not None:
            _ACTIVE_CONTROLLER.cancel()
            context.scene.admm_settings.runtime_status = "Cancelling after current frame…"
        return {"FINISHED"}


class ADMM_OT_clear_cache(Operator):
    bl_idname = "admm.clear_cache"
    bl_label = "Clear Cache"
    bl_description = "Remove only the ADMM cache assigned to the selected Hair"

    def execute(self, context):
        settings = context.scene.admm_settings
        if settings.is_baking:
            self.report({"ERROR"}, "Cancel the bake before clearing its cache")
            return {"CANCELLED"}
        removed = cache.clear_cache(settings.hair)
        settings.runtime_status = "Cache cleared" if removed else "No cache to clear"
        return {"FINISHED"}


class ADMM_OT_apply_recipe(Operator):
    bl_idname = "admm.apply_recipe"
    bl_label = "Apply Recipe"
    bl_description = "Apply the selected bundled recipe to the current ADMM settings"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.admm_settings
        if settings.is_baking:
            self.report({"ERROR"}, "Cancel the bake before changing recipes")
            return {"CANCELLED"}
        try:
            data = recipe.load_bundled_recipe(settings.recipe_preset)
            result = recipe.apply_recipe(settings, data)
        except Exception as exc:
            settings.runtime_status = f"Recipe error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        settings.recipe_name = str(result["name"])
        settings.recipe_description = str(result.get("description") or "")
        skipped = result.get("skipped") or []
        unknown = result.get("unknown") or []
        extra = ""
        if skipped:
            extra += f", skipped {len(skipped)}"
        if unknown:
            extra += f", ignored unknown {len(unknown)}"
        settings.runtime_status = (
            f"Recipe applied: {result['name']} ({len(result['applied'])} parameters{extra})"
        )
        self.report({"INFO"}, settings.runtime_status)
        return {"FINISHED"}


class ADMM_OT_export_recipe(Operator, ExportHelper):
    bl_idname = "admm.export_recipe"
    bl_label = "Export Recipe"
    bl_description = "Write the current ADMM simulation parameters to a recipe JSON file"
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"}, maxlen=255)

    def invoke(self, context, event):
        settings = context.scene.admm_settings
        name = (settings.recipe_name or "custom").strip() or "custom"
        self.filepath = bpy.path.ensure_ext(name, ".json")
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        settings = context.scene.admm_settings
        try:
            data = recipe.build_recipe(
                settings,
                name=settings.recipe_name,
                description=settings.recipe_description,
                addon_version=__version__,
            )
            path = recipe.save_recipe_file(self.filepath, data)
        except Exception as exc:
            settings.runtime_status = f"Recipe export error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        settings.runtime_status = f"Recipe exported: {path.name}"
        self.report({"INFO"}, settings.runtime_status)
        return {"FINISHED"}


class ADMM_OT_import_recipe(Operator, ImportHelper):
    bl_idname = "admm.import_recipe"
    bl_label = "Import Recipe"
    bl_description = "Load ADMM simulation parameters from a recipe JSON file"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"}, maxlen=255)

    def execute(self, context):
        settings = context.scene.admm_settings
        if settings.is_baking:
            self.report({"ERROR"}, "Cancel the bake before importing a recipe")
            return {"CANCELLED"}
        try:
            data = recipe.load_recipe_file(self.filepath)
            result = recipe.apply_recipe(settings, data)
        except Exception as exc:
            settings.runtime_status = f"Recipe import error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        settings.recipe_name = str(result["name"])
        settings.recipe_description = str(result.get("description") or "")
        settings.runtime_status = (
            f"Recipe imported: {result['name']} ({len(result['applied'])} parameters)"
        )
        self.report({"INFO"}, settings.runtime_status)
        return {"FINISHED"}


_CLASSES = (
    ADMMSettings,
    ADMM_OT_pick_hair, ADMM_OT_pick_body, ADMM_OT_pick_clothes,
    ADMM_OT_clear_clothes, ADMM_OT_preflight, ADMM_OT_bake,
    ADMM_OT_cancel_bake, ADMM_OT_clear_cache,
    ADMM_OT_apply_recipe, ADMM_OT_export_recipe, ADMM_OT_import_recipe,
)


def register():
    from . import ui
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.admm_settings = PointerProperty(type=ADMMSettings)
    ui.register()
    cache.register_handlers()


def unregister():
    global _ACTIVE_CONTROLLER, _ACTIVE_OPERATOR
    if _ACTIVE_CONTROLLER is not None:
        _ACTIVE_CONTROLLER.cancel()
    if _ACTIVE_OPERATOR is not None:
        try:
            _ACTIVE_OPERATOR._finish(bpy.context)
        except Exception:
            _ACTIVE_CONTROLLER = None
            _ACTIVE_OPERATOR = None
    else:
        _ACTIVE_CONTROLLER = None
    from . import ui
    cache.unregister_handlers()
    ui.unregister()
    if hasattr(bpy.types.Scene, "admm_settings"):
        del bpy.types.Scene.admm_settings
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
