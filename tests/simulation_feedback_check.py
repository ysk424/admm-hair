"""Regression checks for the bounded Surface Feedback orchestration.

Run this script with Blender so importing the add-on's ``bpy`` modules is
representative of the production environment. No scene data is modified.
"""
from __future__ import annotations

import pathlib
import importlib.util
import sys
from types import SimpleNamespace

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "admm", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)],
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Could not load the ADMM worktree package")
admm = importlib.util.module_from_spec(SPEC)
sys.modules["admm"] = admm
SPEC.loader.exec_module(admm)

from admm import blender_io, simulation  # noqa: E402


class FakeSimulator:
    def __init__(self, reconciled: dict):
        self.reconciled = reconciled
        self.sync_count = 0
        self.reconcile_count = 0

    def sync_display(self, _points: np.ndarray) -> None:
        self.sync_count += 1

    def reconcile_display(self, _pins: np.ndarray) -> dict:
        self.reconcile_count += 1
        return self.reconciled


def run_case(reconciled_points: np.ndarray, diagnostics: dict) -> tuple[list[int], int, int]:
    points = np.zeros((4, 3), dtype=np.float32)
    offsets = np.asarray([0, 4], dtype=np.int32)
    base = blender_io.HairSample(points, points, points, points, offsets)
    simulator = FakeSimulator({"points": reconciled_points, "diagnostics": diagnostics})
    settings = SimpleNamespace(surface_feedback_iterations=4, rod_radius_mm=0.8)
    iteration_requests: list[int] = []

    original = simulation._apply_surface_feedback

    def fake_apply(_hair, desired, _base, iterations, _tolerance):
        desired = np.ascontiguousarray(desired, dtype=np.float32)
        count = max(1, int(iterations))
        iteration_requests.append(count)
        sample = blender_io.HairSample(desired, desired, np.zeros_like(desired), desired, offsets)
        return desired, desired, 0.0, sample, count

    simulation._apply_surface_feedback = fake_apply
    try:
        result = simulation._coupled_display_feedback(
            simulator, {"points": points, "diagnostics": diagnostics}, object(),
            base, points[[0]], settings,
        )
    finally:
        simulation._apply_surface_feedback = original

    return iteration_requests, int(result[4]), simulator.reconcile_count


def check_pin_positions() -> None:
    """Pin targets are strand-major and clamp strands shorter than the stride."""
    points = np.arange(30, dtype=np.float32).reshape(10, 3)
    offsets = np.asarray([0, 4, 6, 10], np.int32)  # strands of 4, 2 and 4 points

    legacy = blender_io.pin_positions(points, offsets, 0)
    np.testing.assert_array_equal(legacy, blender_io.root_positions(points, offsets))

    pinned = blender_io.pin_positions(points, offsets, 2)
    assert pinned.shape == (9, 3), pinned.shape
    # Strand 1 holds only two points, so its third slot repeats the last one
    # instead of running into the next strand.
    np.testing.assert_array_equal(pinned[:, 0], [0, 3, 6, 12, 15, 15, 18, 21, 24])


def main() -> None:
    check_pin_positions()

    acceptable = {
        "max_penetration": 0.0,
        "max_output_center_error": 0.0,
        "max_joint_gap": 0.0,
        "max_tangent_error": 0.0,
    }
    requests, evaluations, reconciliations = run_case(
        np.zeros((4, 3), dtype=np.float32), acceptable,
    )
    assert requests == [4]
    assert evaluations == 4
    assert reconciliations == 1

    rejected = dict(acceptable, max_penetration=1.0)
    requests, evaluations, reconciliations = run_case(
        np.ones((4, 3), dtype=np.float32), rejected,
    )
    assert requests == [4, 1]
    assert evaluations == 5
    assert reconciliations == 1

    print("ADMM Surface Feedback budget checks passed")


if __name__ == "__main__":
    main()
