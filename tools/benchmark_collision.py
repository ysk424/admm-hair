"""Throughput benchmark for predictive BGRP, with an optional tiny reference run."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
import time

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import _admm_native_0_1_0 as native  # noqa: E402


def dense_cube(subdivisions: int, half_extent: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.linspace(-half_extent, half_extent, subdivisions + 1, dtype=np.float32)
    grid_u, grid_v = np.meshgrid(coordinates, coordinates, indexing="ij")
    faces = (
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
        ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
    )
    vertices: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    width = subdivisions + 1
    cells = np.arange(subdivisions, dtype=np.int32)
    cell_u, cell_v = np.meshgrid(cells, cells, indexing="ij")
    i00 = cell_u * width + cell_v
    i10 = (cell_u + 1) * width + cell_v
    i01 = cell_u * width + cell_v + 1
    i11 = (cell_u + 1) * width + cell_v + 1
    local_triangles = np.stack((
        np.stack((i00, i10, i11), axis=-1),
        np.stack((i00, i11, i01), axis=-1),
    ), axis=-2).reshape(-1, 3)
    for normal_value, u_value, v_value in faces:
        normal = np.asarray(normal_value, np.float32)
        axis_u = np.asarray(u_value, np.float32)
        axis_v = np.asarray(v_value, np.float32)
        face_vertices = (
            normal[None, None, :] * half_extent
            + grid_u[:, :, None] * axis_u[None, None, :]
            + grid_v[:, :, None] * axis_v[None, None, :]
        ).reshape(-1, 3)
        oriented = local_triangles.copy()
        a, b, c = face_vertices[oriented[0]]
        if float(np.dot(np.cross(b - a, c - a), normal)) < 0.0:
            oriented[:, [1, 2]] = oriented[:, [2, 1]]
        offset = sum(len(value) for value in vertices)
        vertices.append(np.ascontiguousarray(face_vertices, dtype=np.float32))
        triangles.append(np.ascontiguousarray(oriented + offset, dtype=np.int32))
    return np.concatenate(vertices), np.concatenate(triangles)


def hair(strands: int, points_per_strand: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    side = int(math.ceil(math.sqrt(strands)))
    values = np.linspace(-0.06, 0.06, side, dtype=np.float32)
    grid_y, grid_z = np.meshgrid(values, values, indexing="ij")
    centers = np.stack((grid_y.ravel(), grid_z.ravel()), axis=1)[:strands]
    along = np.linspace(-0.025, 0.025, points_per_strand, dtype=np.float32)
    result = np.empty((strands, points_per_strand, 3), np.float32)
    result[:, :, 0] = 0.095
    result[:, :, 1] = centers[:, 0, None]
    result[:, :, 2] = centers[:, 1, None] + along[None, :]
    points = np.ascontiguousarray(result.reshape(-1, 3))
    offsets = np.arange(0, len(points) + 1, points_per_strand, dtype=np.int32)
    pins = np.ascontiguousarray(points[offsets[:-1]])
    return points, offsets, pins


def parameters(backend: str) -> dict:
    return {
        "fps": 24.0, "linear_density": 0.01, "gravity": [0.0, 0.0, 0.0],
        "global_damping": 0.05, "max_linear_velocity": 20.0,
        "joint_stiffness": 1.0e6, "bend_stiffness": 1.0e-3, "bend_damping": 0.1,
        "main_iterations": 8, "pinned_rods": 0, "rod_radius": 0.0008,
        "contact_margin": 0.0022, "friction": 0.1, "restitution": 0.0,
        "contact_priority_passes": 2, "collision_backend": backend,
        "bone_sample_spacing": 0.01, "bone_hysteresis": 0.01,
        "prediction_distance": 0.01,
        "adaptive_substeps": False, "minimum_substeps": 4, "maximum_substeps": 4,
        "max_motion_per_substep": 0.002, "inactive_rod_threshold": 0.0001,
        "deterministic": True,
    }


def run_backend(backend: str, points: np.ndarray, offsets: np.ndarray, pins: np.ndarray,
                body_vertices: np.ndarray, body_triangles: np.ndarray,
                body_bones: np.ndarray, repetitions: int) -> dict:
    empty_vertices = np.empty((0, 3), np.float32)
    empty_triangles = np.empty((0, 3), np.int32)
    empty_bones = np.empty((0, 2, 3), np.float32)
    started = time.perf_counter()
    solver = native.Simulator(
        points, offsets, body_vertices, body_triangles, body_bones,
        empty_vertices, empty_triangles, empty_bones, parameters(backend),
    )
    construction_ms = (time.perf_counter() - started) * 1000.0
    started = time.perf_counter()
    initial = dict(solver.project_initial(pins))
    initial_ms = (time.perf_counter() - started) * 1000.0
    timings: list[float] = []
    result = initial
    for _ in range(repetitions):
        started = time.perf_counter()
        result = dict(solver.advance(
            1.0 / 24.0, pins, body_vertices, body_bones, empty_vertices, empty_bones,
        ))
        timings.append((time.perf_counter() - started) * 1000.0)
    diagnostics = dict(result["diagnostics"])
    if diagnostics["nan_inf_count"] != 0 or not np.isfinite(result["points"]).all():
        raise RuntimeError(f"{backend} produced invalid state: {diagnostics}")
    if backend == "BONE_GUIDED_OPTIX" and diagnostics["bone_guided_query_count"] <= 0:
        raise RuntimeError("Bone-Guided OptiX benchmark did not execute any BGRP queries")
    if diagnostics["max_penetration"] > 0.01:
        raise RuntimeError(f"{backend} exceeded the 1 cm collision tolerance: {diagnostics}")
    return {
        "construction_ms": construction_ms,
        "initial_projection_ms": initial_ms,
        "advance_median_ms": statistics.median(timings),
        "advance_min_ms": min(timings),
        "advance_max_ms": max(timings),
        "contacts": diagnostics["body_contact_count"],
        "max_penetration_mm": diagnostics["max_penetration"] * 1000.0,
        "bone_guided_queries": diagnostics["bone_guided_query_count"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strands", type=int, default=512)
    parser.add_argument("--points-per-strand", type=int, default=12)
    parser.add_argument("--face-subdivisions", type=int, default=48)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--include-reference", action="store_true",
                        help="Also run the all-triangle reference backend on a small workload")
    parser.add_argument("--target", action="store_true", help="Use about 225k Body triangles and 6k strands")
    args = parser.parse_args()
    if args.target:
        args.strands = 6000
        args.points_per_strand = 12
        args.face_subdivisions = 137
        args.repetitions = min(args.repetitions, 3)
    if min(args.strands, args.points_per_strand, args.face_subdivisions, args.repetitions) <= 0:
        raise ValueError("All benchmark sizes must be positive")
    body_vertices, body_triangles = dense_cube(args.face_subdivisions)
    points, offsets, pins = hair(args.strands, args.points_per_strand)
    body_bones = np.asarray([[[0.0, 0.0, -0.09], [0.0, 0.0, 0.09]]], np.float32)
    optix = run_backend(
        "BONE_GUIDED_OPTIX", points, offsets, pins, body_vertices, body_triangles, body_bones,
        args.repetitions,
    )
    report = {
        "device": dict(native.device_info())["name"],
        "strands": args.strands,
        "rods": args.strands * (args.points_per_strand - 1),
        "body_triangles": int(len(body_triangles)),
        "bone_guided_optix": optix,
    }
    if args.include_reference:
        pair_count = report["rods"] * report["body_triangles"]
        if pair_count > 2_000_000:
            raise ValueError(
                "Reference CUDA Triangles is intentionally all-pairs; use a workload "
                "with rods * triangles <= 2,000,000"
            )
        reference = run_backend(
            "LEGACY_BVH", points, offsets, pins, body_vertices, body_triangles,
            body_bones, args.repetitions,
        )
        report["reference_cuda_triangles"] = reference
        report["advance_speedup"] = reference["advance_median_ms"] / optix["advance_median_ms"]
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
