"""Small native smoke tests; run with Blender's bundled Python."""
from __future__ import annotations

import pathlib
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import _admm_native_0_1_0 as native  # noqa: E402


def parameters() -> dict:
    return {
        "fps": 24.0, "linear_density": 0.01, "gravity": [0.0, 0.0, -9.81],
        "global_damping": 0.05, "max_linear_velocity": 20.0,
        "joint_stiffness": 1.0e6, "bend_stiffness": 1.0e-3, "bend_damping": 0.1,
        "main_iterations": 8, "pinned_rods": 0, "rod_radius": 0.0008, "contact_margin": 0.0,
        "friction": 0.1, "restitution": 0.0, "contact_priority_passes": 8,
        "collision_backend": "LEGACY_BVH", "bone_sample_spacing": 0.01,
        "bone_hysteresis": 0.01, "prediction_distance": 0.01,
        "adaptive_substeps": True, "minimum_substeps": 4, "maximum_substeps": 64,
        "max_motion_per_substep": 0.002,
        "inactive_rod_threshold": 0.0001, "deterministic": True,
    }


def empty_mesh():
    return np.empty((0, 3), np.float32), np.empty((0, 3), np.int32)


def empty_bones():
    return np.empty((0, 2, 3), np.float32)


def center_bone(scale=0.009):
    return np.asarray([[[0.0, 0.0, -scale], [0.0, 0.0, scale]]], np.float32)


def cube_mesh(scale=0.01):
    s = np.float32(scale)
    vertices = np.asarray([
        [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
        [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s],
    ], np.float32)
    triangles = np.asarray([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], np.int32)
    return vertices, triangles


def plane_mesh():
    vertices = np.asarray([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
    triangles = np.asarray([[0, 1, 2], [0, 2, 3]], np.int32)
    return vertices, triangles


def main() -> None:
    info = native.device_info()
    assert info["cuda_available"], info
    points = np.asarray([[0, 0, 0], [0, 0, -0.05], [0, 0, -0.10], [0, 0, -0.15]], np.float32)
    offsets = np.asarray([0, 4], np.int32)
    vertices, triangles = empty_mesh()
    bones = empty_bones()
    solver = native.Simulator(points, offsets, vertices, triangles, bones, vertices, triangles, bones, parameters())
    initial = solver.project_initial(points[[0]])
    assert initial["points"].shape == points.shape
    assert np.isfinite(initial["points"]).all()
    advanced = solver.advance(1.0 / 24.0, points[[0]], vertices, bones, vertices, bones)
    assert np.isfinite(advanced["points"]).all()
    assert advanced["diagnostics"]["substep_count"] >= 4
    solver.sync_display(np.ascontiguousarray(advanced["points"], dtype=np.float32))
    reconciled = solver.reconcile_display(points[[0]])
    assert np.isfinite(reconciled["points"]).all()

    # Every public native array/parameter boundary must reject non-finite input
    # before it can contaminate persistent device state.
    bad_points = points.copy()
    bad_points[1, 0] = np.nan
    try:
        native.Simulator(bad_points, offsets, vertices, triangles, bones, vertices, triangles, bones, parameters())
    except ValueError:
        pass
    else:
        raise AssertionError("NaN hair input was accepted")
    bad_parameters = parameters()
    bad_parameters["rod_radius"] = float("nan")
    try:
        native.Simulator(points, offsets, vertices, triangles, bones, vertices, triangles, bones, bad_parameters)
    except ValueError:
        pass
    else:
        raise AssertionError("NaN solver parameter was accepted")
    bad_roots = points[[0]].copy()
    bad_roots[0, 2] = np.inf
    try:
        solver.advance(1.0 / 24.0, bad_roots, vertices, bones, vertices, bones)
    except ValueError:
        pass
    else:
        raise AssertionError("Inf root target was accepted")

    # Identical input on one GPU must reproduce exactly in deterministic mode.
    solver_a = native.Simulator(points, offsets, vertices, triangles, bones, vertices, triangles, bones, parameters())
    solver_b = native.Simulator(points, offsets, vertices, triangles, bones, vertices, triangles, bones, parameters())
    solver_a.project_initial(points[[0]])
    solver_b.project_initial(points[[0]])
    repeat_a = solver_a.advance(1.0 / 24.0, points[[0]], vertices, bones, vertices, bones)["points"]
    repeat_b = solver_b.advance(1.0 / 24.0, points[[0]], vertices, bones, vertices, bones)["points"]
    assert np.array_equal(repeat_a, repeat_b)

    malformed = np.asarray([[0, 0, 0], [0, 0, -0.01], [0, 0, -0.01005], [0, 0, -0.02]], np.float32)
    try:
        native.Simulator(
            malformed, np.asarray([0, 4], np.int32), vertices, triangles, bones,
            vertices, triangles, bones, parameters()
        )
    except ValueError:
        pass
    else:
        raise AssertionError("A non-tail inactive rod was accepted")

    # Consecutive 0.06 mm source segments are an inactive collapsed tail.  Their
    # cumulative distance exceeds the 0.1 mm threshold, so classification must
    # use immutable source edges rather than previously collapsed particles.
    tail_points = np.asarray([
        [0, 0, 0], [0, 0, -0.01], [0, 0, -0.01006], [0, 0, -0.01012],
    ], np.float32)
    tail_solver = native.Simulator(
        tail_points, np.asarray([0, 4], np.int32), vertices, triangles, bones,
        vertices, triangles, bones, parameters()
    )
    tail_result = tail_solver.project_initial(tail_points[[0]])
    assert tail_result["diagnostics"]["active_rod_count"] == 1
    assert tail_result["diagnostics"]["inactive_rod_count"] == 2
    np.testing.assert_allclose(tail_result["points"][-1], tail_result["points"][-2], atol=1e-7)

    # A completely collapsed strand has no BGRP samples. It remains valid and
    # must not attempt a zero-sized OptiX launch when a collider is present.
    collapsed_parameters = parameters()
    collapsed_parameters["collision_backend"] = "BONE_GUIDED_OPTIX"
    collapsed_points = np.asarray([[0, 0, 0], [0, 0, -0.00005]], np.float32)
    collapsed_solver = native.Simulator(
        collapsed_points, np.asarray([0, 2], np.int32), cube_mesh()[0], cube_mesh()[1],
        center_bone(), vertices, triangles, bones, collapsed_parameters,
    )
    collapsed_result = collapsed_solver.project_initial(collapsed_points[[0]])
    assert collapsed_result["diagnostics"]["active_rod_count"] == 0
    assert collapsed_result["diagnostics"]["inactive_rod_count"] == 1
    np.testing.assert_allclose(collapsed_result["points"][1], collapsed_result["points"][0], atol=1e-7)

    # A finite capsule crossing a two-sided triangle plane must contact even
    # though neither endpoint is used as the persistent state.
    plane_vertices, plane_triangles = plane_mesh()
    crossing = np.asarray([[0, 0, 0.002], [0.004, 0, -0.002], [0.008, 0, -0.004]], np.float32)
    plane_solver = native.Simulator(
        crossing, np.asarray([0, 3], np.int32), vertices, triangles, bones,
        plane_vertices, plane_triangles, bones, parameters(),
    )
    plane_result = plane_solver.project_initial(crossing[[0]])
    assert plane_result["diagnostics"]["clothes_contact_count"] > 0
    assert np.isfinite(plane_result["points"]).all()

    # Degenerate triangles are ignored instead of producing an arbitrary
    # normal or a division by zero in the closest-point routine.
    degenerate_vertices = np.zeros((3, 3), np.float32)
    degenerate_triangles = np.asarray([[0, 1, 2]], np.int32)
    degenerate_solver = native.Simulator(
        crossing, np.asarray([0, 3], np.int32), vertices, triangles, bones,
        degenerate_vertices, degenerate_triangles, bones, parameters(),
    )
    degenerate_result = degenerate_solver.project_initial(crossing[[0]])
    assert degenerate_result["diagnostics"]["clothes_contact_count"] == 0
    assert np.isfinite(degenerate_result["points"]).all()

    # Parity must recognize a rod initialized deep inside a closed Body.
    cube_vertices, cube_triangles = cube_mesh()
    inside = np.asarray([[0, 0, 0], [0, 0, 0.003], [0, 0, 0.006]], np.float32)
    body_solver = native.Simulator(
        inside, np.asarray([0, 3], np.int32), cube_vertices, cube_triangles, bones,
        vertices, triangles, bones, parameters(),
    )
    body_result = body_solver.project_initial(inside[[0]])
    assert body_result["diagnostics"]["body_contact_count"] > 0
    assert body_result["diagnostics"]["nan_inf_count"] == 0

    # The OptiX backend samples the complete finite rods, selects the centre
    # guide, and pushes a deeply embedded strand toward the bone-hidden side.
    optix_parameters = parameters()
    optix_parameters["collision_backend"] = "BONE_GUIDED_OPTIX"
    guided_points = np.asarray([
        [0.004, 0.0, -0.006], [0.004, 0.0, 0.0], [0.004, 0.0, 0.006],
    ], np.float32)
    guides = center_bone()
    optix_solver = native.Simulator(
        guided_points, np.asarray([0, 3], np.int32), cube_vertices, cube_triangles, guides,
        vertices, triangles, bones, optix_parameters,
    )
    optix_result = optix_solver.project_initial(guided_points[[0]])
    assert optix_result["diagnostics"]["body_contact_count"] > 0
    assert optix_result["diagnostics"]["bone_guided_query_count"] > 0
    assert optix_result["diagnostics"]["nan_inf_count"] == 0
    assert optix_result["diagnostics"]["bvh_traversal_overflow_count"] == 0
    assert optix_result["diagnostics"]["max_penetration"] <= 1.0e-4, optix_result["diagnostics"]
    optix_advanced = optix_solver.advance(
        1.0 / 24.0, guided_points[[0]], cube_vertices, guides, vertices, bones,
    )
    assert optix_advanced["diagnostics"]["bone_guided_query_count"] > 0
    assert optix_advanced["diagnostics"]["nan_inf_count"] == 0

    # Predictive contact must carry a strand ahead of an animated collider
    # without accepting penetration or sacrificing ADMM segment lengths. The
    # cube moves 15 mm in one frame, so the 2 mm relative-motion budget must
    # split the frame into at least eight substeps.
    predictive_parameters = dict(optix_parameters)
    predictive_parameters.update({
        "gravity": [0.0, 0.0, 0.0],
        "joint_stiffness": 1.0e8,
        "main_iterations": 12,
        "contact_priority_passes": 6,
        "minimum_substeps": 1,
        "bone_sample_spacing": 0.005,
    })
    outside_points = np.asarray([
        [0.020, 0.0, -0.006], [0.020, 0.0, 0.0], [0.020, 0.0, 0.006],
    ], np.float32)
    moving_body_solver = native.Simulator(
        outside_points, np.asarray([0, 3], np.int32), cube_vertices, cube_triangles, guides,
        vertices, triangles, bones, predictive_parameters,
    )
    moving_body_solver.project_initial(outside_points[[0]])
    body_delta = np.asarray([0.015, 0.0, 0.0], np.float32)
    moving_body_result = moving_body_solver.advance(
        1.0 / 24.0, outside_points[[0]], cube_vertices + body_delta,
        guides + body_delta, vertices, bones,
    )
    moving_diagnostics = moving_body_result["diagnostics"]
    assert moving_diagnostics["substep_count"] >= 8, moving_diagnostics
    assert moving_diagnostics["body_contact_count"] > 0, moving_diagnostics
    assert moving_diagnostics["max_penetration"] <= 1.0e-5, moving_diagnostics
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(moving_body_result["points"], axis=0), axis=1),
        np.full(2, 0.006, np.float32), atol=5.0e-5,
    )

    # A legacy single-point root may request an impossible path through the
    # body. Contact wins, then stretch is re-converged without re-imposing the
    # root, so the strand drapes on the safe side instead of collapsing.
    crossing_root_solver = native.Simulator(
        outside_points, np.asarray([0, 3], np.int32), cube_vertices, cube_triangles, guides,
        vertices, triangles, bones, predictive_parameters,
    )
    crossing_root_solver.project_initial(outside_points[[0]])
    crossing_root = np.asarray([[-0.020, 0.0, -0.006]], np.float32)
    crossing_root_result = crossing_root_solver.advance(
        1.0 / 24.0, crossing_root, cube_vertices, guides, vertices, bones,
    )
    crossing_diagnostics = crossing_root_result["diagnostics"]
    assert crossing_diagnostics["body_contact_count"] > 0, crossing_diagnostics
    assert crossing_diagnostics["max_penetration"] <= 1.0e-5, crossing_diagnostics
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(crossing_root_result["points"], axis=0), axis=1),
        np.full(2, 0.006, np.float32), atol=5.0e-5,
    )

    optix_clothes_solver = native.Simulator(
        guided_points, np.asarray([0, 3], np.int32), vertices, triangles, bones,
        cube_vertices, cube_triangles, guides, optix_parameters,
    )
    optix_clothes_result = optix_clothes_solver.project_initial(guided_points[[0]])
    assert optix_clothes_result["diagnostics"]["clothes_contact_count"] > 0
    assert optix_clothes_result["diagnostics"]["bone_guided_query_count"] > 0
    assert optix_clothes_result["diagnostics"]["nan_inf_count"] == 0

    # A non-empty OptiX collider cannot silently fall back when armature data
    # is missing; the comparison backend remains explicit and reproducible.
    try:
        native.Simulator(
            guided_points, np.asarray([0, 3], np.int32), cube_vertices, cube_triangles, bones,
            vertices, triangles, bones, optix_parameters,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Bone-Guided OptiX accepted a collider without guides")

    # Target-scene capacity: 6,000 independent 12-point strands / 66,000 rods.
    strand = np.stack((np.zeros(12), np.zeros(12), -np.arange(12) * 0.01), axis=1).astype(np.float32)
    capacity_points = np.ascontiguousarray(np.tile(strand, (6000, 1)))
    capacity_offsets = np.arange(0, 6000 * 12 + 1, 12, dtype=np.int32)
    capacity_roots = capacity_points[capacity_offsets[:-1]]
    capacity_solver = native.Simulator(
        capacity_points, capacity_offsets, vertices, triangles, bones,
        vertices, triangles, bones, parameters()
    )
    capacity_result = capacity_solver.project_initial(np.ascontiguousarray(capacity_roots))
    assert capacity_result["diagnostics"]["active_rod_count"] == 66000
    assert capacity_result["points"].shape == (72000, 3)
    assert np.isfinite(capacity_result["points"]).all()

    # Pinned leading rods are kinematic: their points must reproduce the pin
    # targets exactly and must not fall, so an upward root direction survives.
    up = np.stack((np.zeros(12), np.zeros(12), np.arange(12) * 0.02), axis=1).astype(np.float32)
    pin_parameters = parameters()
    pin_parameters["pinned_rods"] = 2
    pin_solver = native.Simulator(
        up, np.asarray([0, 12], np.int32), vertices, triangles, bones,
        vertices, triangles, bones, pin_parameters,
    )
    assert pin_solver.pin_stride == 3
    pin_targets = np.ascontiguousarray(up[:3])
    pin_solver.project_initial(pin_targets)
    for _ in range(8):
        pinned_result = pin_solver.advance(1.0 / 24.0, pin_targets, vertices, bones, vertices, bones)
    np.testing.assert_allclose(pinned_result["points"][:3], pin_targets, atol=1e-6)
    assert pinned_result["points"][2, 2] > pinned_result["points"][1, 2] > pinned_result["points"][0, 2]
    assert pinned_result["diagnostics"]["nan_inf_count"] == 0

    # The pin array must describe curves x (pinned_rods + 1) points.
    try:
        pin_solver.advance(1.0 / 24.0, np.ascontiguousarray(up[[0]]), vertices, bones, vertices, bones)
    except ValueError:
        pass
    else:
        raise AssertionError("A short pin target array was accepted")

    # Substeps follow measured motion, so a still strand must not climb to the
    # maximum the way the free-fall velocity estimate used to force it to.
    still = native.Simulator(
        up, np.asarray([0, 12], np.int32), vertices, triangles, bones,
        vertices, triangles, bones, pin_parameters,
    )
    still.project_initial(pin_targets)
    for _ in range(12):
        still_result = still.advance(1.0 / 24.0, pin_targets, vertices, bones, vertices, bones)
    assert not still_result["diagnostics"]["substep_clamped"], still_result["diagnostics"]
    assert still_result["diagnostics"]["substep_count"] < 64, still_result["diagnostics"]

    print(f"ADMM native {native.__version__}: {info['name']} validation suite passed")


if __name__ == "__main__":
    main()
