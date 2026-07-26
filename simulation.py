"""Frame-by-frame Blender orchestration for the ADMM CUDA core."""
from __future__ import annotations

import importlib
import json
import time
from dataclasses import dataclass
from typing import Any, Generator

import bpy
import numpy as np

from . import blender_io, cache
from .diagnostics import FrameDiagnostics, native_parameters


NATIVE_MODULE_NAME = "_admm_native_0_1_0"


def load_native():
    package_name = f"{__package__}.{NATIVE_MODULE_NAME}" if __package__ else NATIVE_MODULE_NAME
    try:
        return importlib.import_module(package_name)
    except Exception as exc:
        raise RuntimeError(
            "ADMM CUDA native module could not be loaded. Build the CPython 3.13 "
            "Windows module with CUDA 12.9; no CPU/Warp fallback is provided. "
            f"Original error: {exc}"
        ) from exc


@dataclass
class BakeProgress:
    frame: int
    completed_frames: int
    total_frames: int
    elapsed_seconds: float
    estimated_seconds: float
    diagnostics: FrameDiagnostics
    device: str
    native_version: str

    @property
    def message(self) -> str:
        suffix = " (substeps clamped)" if self.diagnostics.substep_clamped else ""
        return (
            f"Frame {self.frame}  {self.completed_frames}/{self.total_frames} | "
            f"substeps {self.diagnostics.substep_count} | "
            f"contacts {self.diagnostics.body_contact_count + self.diagnostics.clothes_contact_count} | "
            f"feedback {self.diagnostics.surface_feedback_evaluation_count} | "
            f"{self.elapsed_seconds:.1f}s{suffix}"
        )


class BakeController:
    def __init__(self):
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


def _fps(scene) -> float:
    return float(scene.render.fps) / max(float(scene.render.fps_base), 1.0e-8)


def _as_native_diagnostics(frame: int, result: dict[str, Any], feedback_error: float,
                           feedback_evaluations: int, reconciliation_count: int,
                           ) -> FrameDiagnostics:
    values = dict(result.get("diagnostics", {}))
    values["max_surface_feedback_error"] = float(feedback_error)
    values["surface_feedback_evaluation_count"] = int(feedback_evaluations)
    values["native_reconciliation_count"] = int(reconciliation_count)
    return FrameDiagnostics.from_native(frame, values)


def _emit_verbose_diagnostics(settings, diagnostics: FrameDiagnostics) -> None:
    if bool(settings.verbose_diagnostics):
        print("ADMM_DIAGNOSTICS " + json.dumps(
            diagnostics.json_value(), sort_keys=True, ensure_ascii=True,
        ))


def _apply_surface_feedback(hair, desired_world: np.ndarray, base_sample: blender_io.HairSample,
                            iterations: int, tolerance: float = 1.0e-4,
                            ) -> tuple[np.ndarray, np.ndarray, float, blender_io.HairSample, int]:
    """Find source-local points whose evaluated result matches desired world points."""
    desired = np.ascontiguousarray(desired_world, dtype=np.float32)
    local = blender_io.world_to_local(hair, desired, base_sample.modifier_offset_world)
    maximum_error = float("inf")
    actual = base_sample.evaluated_world
    actual_sample = base_sample
    evaluation_count = 0
    for _iteration in range(max(1, int(iterations))):
        blender_io.write_local_points(hair, local)
        bpy.context.view_layer.update()
        actual_sample = blender_io.sample_hair(
            hair, curve_offsets_hint=base_sample.curve_offsets,
        )
        evaluation_count += 1
        actual = actual_sample.evaluated_world
        errors = np.linalg.norm(actual - desired, axis=1)
        maximum_error = float(errors.max(initial=0.0))
        if maximum_error <= float(tolerance):
            break
        corrected_source_world = actual_sample.original_world + (desired - actual)
        local = blender_io.world_to_local(hair, corrected_source_world)
    return (
        actual_sample.local,
        np.ascontiguousarray(actual),
        maximum_error,
        actual_sample,
        evaluation_count,
    )


def _coupled_display_feedback(simulator, result: dict[str, Any], hair,
                              base_sample: blender_io.HairSample, pins: np.ndarray,
                              settings) -> tuple[
                                  np.ndarray, np.ndarray, float, dict[str, Any], int, int,
                              ]:
    """Apply a bounded modifier inversion, then reconcile native contact once."""
    passes = max(1, int(settings.surface_feedback_iterations))
    radius = float(settings.rod_radius_mm) * 1.0e-3
    contact_tolerance = max(radius * 0.05, 1.0e-6)
    local, actual, feedback_error, actual_sample, evaluation_count = _apply_surface_feedback(
        hair, np.asarray(result["points"], dtype=np.float32), base_sample, passes,
        contact_tolerance,
    )
    simulator.sync_display(actual)
    result = dict(simulator.reconcile_display(pins))
    reconciliation_count = 1
    diagnostics = result.get("diagnostics", {})
    reconciliation_error = float(np.linalg.norm(
        np.asarray(result["points"], dtype=np.float32) - actual, axis=1,
    ).max(initial=0.0))
    acceptable = (
        feedback_error <= contact_tolerance
        and reconciliation_error <= contact_tolerance
        and float(diagnostics.get("max_penetration", float("inf"))) <= contact_tolerance
        and float(diagnostics.get("max_output_center_error", float("inf"))) <= 1.0e-4
        and float(diagnostics.get("max_joint_gap", float("inf"))) <= max(radius, 1.0e-4)
        and float(diagnostics.get("max_tangent_error", float("inf"))) <= 10.0
    )
    if not acceptable:
        # The native projection changed the accepted display pose. One final
        # evaluation uses the latest modifier offset instead of restarting a
        # second full fixed-point loop.
        local, actual, feedback_error, _actual_sample, final_evaluations = _apply_surface_feedback(
            hair, np.asarray(result["points"], dtype=np.float32), actual_sample, 1,
            contact_tolerance,
        )
        evaluation_count += final_evaluations
    return local, actual, feedback_error, result, evaluation_count, reconciliation_count


def _validate_topology(name: str, first: blender_io.MeshSample, current: blender_io.MeshSample) -> None:
    if first.vertices_world.shape != current.vertices_world.shape:
        raise RuntimeError(f"{name} evaluated vertex count changed during the bake")
    if first.triangles.shape != current.triangles.shape or not np.array_equal(first.triangles, current.triangles):
        raise RuntimeError(f"{name} evaluated triangle topology changed during the bake")


def _empty_guides() -> blender_io.GuideSample:
    return blender_io.GuideSample(np.empty((0, 2, 3), dtype=np.float32), (), "")


def _sample_guides(
    obj, depsgraph, collision_backend: str, *, cache_fallback=None,
) -> blender_io.GuideSample:
    if collision_backend != "BONE_GUIDED_OPTIX" or obj is None:
        return _empty_guides()
    return blender_io.extract_deform_bones(
        obj, depsgraph, cache_fallback=cache_fallback,
    )


def _validate_guide_topology(name: str, first: blender_io.GuideSample,
                             current: blender_io.GuideSample) -> None:
    if first.armature_name != current.armature_name or first.names != current.names:
        raise RuntimeError(f"{name} deform-bone topology changed during the bake")


def check_native_ready(settings) -> dict[str, Any]:
    native = load_native()
    info = dict(native.device_info())
    if not bool(info.get("cuda_available", False)):
        raise RuntimeError(str(info.get("error", "No compatible CUDA device")))
    if settings.collision_backend == "BONE_GUIDED_OPTIX":
        blender_io.extract_deform_bones(settings.body)
        if settings.clothes is not None:
            blender_io.extract_deform_bones(
                settings.clothes, cache_fallback=settings.body,
            )
    return info


def bake_generator(context, settings, controller: BakeController) -> Generator[BakeProgress, None, cache.CacheRecord]:
    """Bake inclusive frames, yielding only after a cache frame is durable."""
    scene = context.scene
    hair, body, clothes = settings.hair, settings.body, settings.clothes
    blender_io.validate_objects(hair, body, clothes)
    start = int(settings.start_frame)
    end = int(settings.end_frame)
    if start > end:
        raise ValueError("Start Frame must not exceed End Frame")
    native = load_native()
    device = dict(native.device_info())
    if not device.get("cuda_available", False):
        raise RuntimeError(str(device.get("error", "No CUDA device")))

    total = end - start + 1
    started = time.perf_counter()
    previous_frame = int(scene.frame_current)
    writer: cache.CacheWriter | None = None
    completed = 0
    record: cache.CacheRecord | None = None
    original_cache = cache.get_cache(hair, allow_stale=True)
    restore_local = (
        np.ascontiguousarray(original_cache.restore_values.copy(), dtype=np.float32)
        if original_cache is not None else blender_io.read_local_points(hair)
    )

    with cache.muted_handlers():
        try:
            blender_io.write_local_points(hair, restore_local)
            scene.frame_set(start)
            depsgraph = context.evaluated_depsgraph_get()
            hair_start = blender_io.sample_hair(hair, depsgraph)
            body_start = blender_io.extract_mesh(body, depsgraph)
            clothes_start = blender_io.extract_mesh(clothes, depsgraph)
            body_guides_start = _sample_guides(body, depsgraph, settings.collision_backend)
            clothes_guides_start = _sample_guides(
                clothes, depsgraph, settings.collision_backend, cache_fallback=body,
            )
            offsets = hair_start.curve_offsets
            topology = blender_io.topology_digest(
                offsets, body_start, clothes_start, body_guides_start, clothes_guides_start,
            )
            identity = cache.build_identity(
                hair, body, clothes, settings, topology,
                blender_io.points_digest(hair_start.evaluated_world), _fps(scene),
            )
            if original_cache is not None:
                cache.clear_cache(hair)
                blender_io.write_local_points(hair, restore_local)
                scene.frame_set(start)
                hair_start = blender_io.sample_hair(hair)
            writer = cache.CacheWriter(hair, identity, restore_local)

            parameters = native_parameters(settings, _fps(scene))
            simulator = native.Simulator(
                hair_start.evaluated_world,
                offsets,
                body_start.vertices_world,
                body_start.triangles,
                body_guides_start.segments_world,
                clothes_start.vertices_world,
                clothes_start.triangles,
                clothes_guides_start.segments_world,
                parameters,
            )
            pins = blender_io.pin_positions(
                hair_start.evaluated_world, offsets, settings.pinned_rods,
            )
            result = dict(simulator.project_initial(pins))
            (
                local, actual_world, feedback_error, result,
                feedback_evaluations, reconciliations,
            ) = _coupled_display_feedback(
                simulator, result, hair, hair_start, pins, settings,
            )
            diag = _as_native_diagnostics(
                start, result, feedback_error, feedback_evaluations, reconciliations,
            )
            _emit_verbose_diagnostics(settings, diag)
            writer.write_frame(start, local, diag.json_value())
            completed = 1
            elapsed = time.perf_counter() - started
            yield BakeProgress(
                start, completed, total, elapsed, elapsed * total,
                diag, str(device.get("name", "CUDA")), str(native.__version__),
            )

            frame_dt = 1.0 / _fps(scene)
            for frame in range(start + 1, end + 1):
                if controller.cancelled:
                    break
                blender_io.write_local_points(hair, restore_local)
                scene.frame_set(frame)
                depsgraph = context.evaluated_depsgraph_get()
                hair_base = blender_io.sample_hair(hair, depsgraph)
                body_sample = blender_io.extract_mesh(body, depsgraph)
                clothes_sample = blender_io.extract_mesh(clothes, depsgraph)
                body_guides = _sample_guides(body, depsgraph, settings.collision_backend)
                clothes_guides = _sample_guides(
                    clothes, depsgraph, settings.collision_backend, cache_fallback=body,
                )
                if not np.array_equal(offsets, hair_base.curve_offsets):
                    raise RuntimeError("Hair strand topology changed during the bake")
                _validate_topology(body.name, body_start, body_sample)
                if clothes is not None:
                    _validate_topology(clothes.name, clothes_start, clothes_sample)
                _validate_guide_topology(body.name, body_guides_start, body_guides)
                if clothes is not None:
                    _validate_guide_topology(clothes.name, clothes_guides_start, clothes_guides)
                pins = blender_io.pin_positions(
                    hair_base.evaluated_world, offsets, settings.pinned_rods,
                )
                result = dict(simulator.advance(
                    frame_dt, pins,
                    body_sample.vertices_world, body_guides.segments_world,
                    clothes_sample.vertices_world, clothes_guides.segments_world,
                ))
                (
                    local, actual_world, feedback_error, result,
                    feedback_evaluations, reconciliations,
                ) = _coupled_display_feedback(
                    simulator, result, hair, hair_base, pins, settings,
                )
                diag = _as_native_diagnostics(
                    frame, result, feedback_error, feedback_evaluations, reconciliations,
                )
                _emit_verbose_diagnostics(settings, diag)
                writer.write_frame(frame, local, diag.json_value())
                completed += 1
                elapsed = time.perf_counter() - started
                estimated = elapsed * total / max(completed, 1)
                yield BakeProgress(
                    frame, completed, total, elapsed, estimated,
                    diag, str(device.get("name", "CUDA")), str(native.__version__),
                )
            record = writer.close(complete=(completed == total and not controller.cancelled))
            writer = None
        finally:
            if writer is not None:
                try:
                    record = writer.close(complete=False)
                except Exception:
                    record = None
            target_frame = int(scene.frame_current)
            if record is not None and record.has_frame(target_frame):
                cache.apply_frame(record, hair, target_frame)
            else:
                blender_io.write_local_points(hair, restore_local)
                if target_frame != previous_frame:
                    scene.frame_set(previous_frame)
            blender_io.force_viewport_refresh()

    if record is None:
        raise RuntimeError("Bake ended without creating a cache")
    return record
