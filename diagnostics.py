"""Parameter snapshots and diagnostics shared by the ADMM UI and cache."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


PARAMETER_NAMES = (
    "linear_density_g_m", "gravity", "global_damping",
    "max_linear_velocity",
    "joint_stiffness_exponent", "bend_stiffness_exponent",
    "bend_damping", "main_iterations", "pinned_rods", "rod_radius_mm",
    "contact_margin_mm", "friction", "restitution",
    "contact_priority_passes", "collision_backend", "bone_sample_spacing_mm",
    "bone_hysteresis_mm", "collision_prediction_distance_mm",
    "adaptive_substeps", "minimum_substeps",
    "maximum_substeps", "max_motion_per_substep_mm", "inactive_rod_threshold_mm",
    "surface_feedback_iterations", "deterministic",
)


def settings_snapshot(settings: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in PARAMETER_NAMES:
        value = getattr(settings, name)
        if name == "gravity":
            value = [float(component) for component in value]
        elif isinstance(value, bool):
            value = bool(value)
        elif isinstance(value, int):
            value = int(value)
        elif isinstance(value, float):
            value = float(value)
        result[name] = value
    result["start_frame"] = int(settings.start_frame)
    result["end_frame"] = int(settings.end_frame)
    return result


def stable_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class FrameDiagnostics:
    frame: int = 0
    substep_count: int = 0
    active_rod_count: int = 0
    inactive_rod_count: int = 0
    body_contact_count: int = 0
    clothes_contact_count: int = 0
    surface_feedback_evaluation_count: int = 0
    native_reconciliation_count: int = 0
    max_penetration: float = 0.0
    max_joint_gap: float = 0.0
    max_bend_error: float = 0.0
    max_tangent_error: float = 0.0
    max_collider_vertex_motion: float = 0.0
    max_hair_center_motion: float = 0.0
    max_output_center_error: float = 0.0
    max_surface_feedback_error: float = 0.0
    nan_inf_count: int = 0
    bvh_traversal_overflow_count: int = 0
    bone_guided_query_count: int = 0
    substep_clamped: bool = False

    @classmethod
    def from_native(cls, frame: int, values: dict[str, Any]) -> "FrameDiagnostics":
        field_names = set(cls.__dataclass_fields__)
        clean = {key: value for key, value in values.items() if key in field_names and key != "frame"}
        return cls(frame=int(frame), **clean)

    def json_value(self) -> dict[str, Any]:
        return asdict(self)


def native_parameters(settings: Any, fps: float) -> dict[str, Any]:
    """Convert Blender UI units to SI units consumed by the CUDA core."""
    snap = settings_snapshot(settings)
    return {
        "fps": float(fps),
        "linear_density": float(snap["linear_density_g_m"]) * 1.0e-3,
        "gravity": snap["gravity"],
        "global_damping": float(snap["global_damping"]),
        "max_linear_velocity": float(snap["max_linear_velocity"]),
        "joint_stiffness": 10.0 ** float(snap["joint_stiffness_exponent"]),
        "bend_stiffness": 10.0 ** float(snap["bend_stiffness_exponent"]),
        "bend_damping": float(snap["bend_damping"]),
        "main_iterations": int(snap["main_iterations"]),
        "pinned_rods": int(snap["pinned_rods"]),
        "rod_radius": float(snap["rod_radius_mm"]) * 1.0e-3,
        "contact_margin": float(snap["contact_margin_mm"]) * 1.0e-3,
        "friction": float(snap["friction"]),
        "restitution": float(snap["restitution"]),
        "contact_priority_passes": int(snap["contact_priority_passes"]),
        "collision_backend": str(snap["collision_backend"]),
        "bone_sample_spacing": float(snap["bone_sample_spacing_mm"]) * 1.0e-3,
        "bone_hysteresis": float(snap["bone_hysteresis_mm"]) * 1.0e-3,
        "prediction_distance": float(snap["collision_prediction_distance_mm"]) * 1.0e-3,
        "adaptive_substeps": bool(snap["adaptive_substeps"]),
        "minimum_substeps": int(snap["minimum_substeps"]),
        "maximum_substeps": int(snap["maximum_substeps"]),
        "max_motion_per_substep": float(snap["max_motion_per_substep_mm"]) * 1.0e-3,
        "inactive_rod_threshold": float(snap["inactive_rod_threshold_mm"]) * 1.0e-3,
        "deterministic": bool(snap["deterministic"]),
    }
