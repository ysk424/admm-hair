"""Pure-Python recipe serialize / validate / round-trip checks."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
from types import SimpleNamespace


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import recipe as recipe_mod  # noqa: E402
from diagnostics import PARAMETER_NAMES  # noqa: E402


def _fake_settings(**overrides):
    base = {
        "linear_density_g_m": 10.0,
        "gravity": (0.0, 0.0, -9.81),
        "global_damping": 0.05,
        "max_linear_velocity": 2.0,
        "joint_stiffness_exponent": 6.0,
        "bend_stiffness_exponent": -3.0,
        "bend_damping": 0.1,
        "main_iterations": 8,
        "pinned_rods": 2,
        "rod_radius_mm": 0.8,
        "contact_margin_mm": 2.2,
        "friction": 0.1,
        "restitution": 0.0,
        "contact_priority_passes": 2,
        "collision_backend": "BONE_GUIDED_OPTIX",
        "bone_sample_spacing_mm": 10.0,
        "bone_hysteresis_mm": 10.0,
        "collision_prediction_distance_mm": 10.0,
        "adaptive_substeps": True,
        "minimum_substeps": 4,
        "maximum_substeps": 64,
        "max_motion_per_substep_mm": 2.0,
        "inactive_rod_threshold_mm": 0.1,
        "surface_feedback_iterations": 4,
        "deterministic": True,
        "start_frame": 1,
        "end_frame": 250,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def main() -> None:
    settings = _fake_settings()
    built = recipe_mod.build_recipe(
        settings, name="unit", description="round trip", addon_version="0.1.0",
    )
    assert built["schema"] == recipe_mod.RECIPE_SCHEMA
    assert set(built["parameters"]) == set(PARAMETER_NAMES)
    assert "start_frame" not in built["parameters"]

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "unit.json"
        recipe_mod.save_recipe_file(path, built)
        loaded = recipe_mod.load_recipe_file(path)
        assert loaded["name"] == "unit"
        assert loaded["parameters"]["linear_density_g_m"] == 10.0

        target = _fake_settings(
            linear_density_g_m=99.0,
            bend_stiffness_exponent=3.0,
            pinned_rods=0,
            global_damping=9.0,
        )
        result = recipe_mod.apply_recipe(target, loaded)
        assert "linear_density_g_m" in result["applied"]
        assert target.linear_density_g_m == 10.0
        assert target.bend_stiffness_exponent == -3.0
        assert target.pinned_rods == 2
        assert target.global_damping == 0.05

    bundled = recipe_mod.list_bundled_recipes()
    assert bundled, "expected bundled recipes under recipes/"
    ids = {entry["id"] for entry in bundled}
    for required in ("default", "restrained", "anchored", "soft_flow", "heavy_wet"):
        assert required in ids, f"missing bundled recipe {required}"

    restrained = recipe_mod.load_bundled_recipe("restrained")
    assert restrained["parameters"]["bend_stiffness_exponent"] == 1.0
    assert restrained["parameters"]["global_damping"] == 1.0

    try:
        recipe_mod.validate_recipe({"schema": "nope", "schema_version": 1, "parameters": {}})
        raise AssertionError("expected schema rejection")
    except ValueError:
        pass

    try:
        recipe_mod.validate_recipe({
            "schema": recipe_mod.RECIPE_SCHEMA,
            "schema_version": 1,
            "parameters": {"not_a_real_param": 1},
        })
        raise AssertionError("expected empty-known rejection")
    except ValueError:
        pass

    # Forward-compatible unknown keys are tolerated when known keys exist.
    forward = recipe_mod.validate_recipe({
        "schema": recipe_mod.RECIPE_SCHEMA,
        "schema_version": 1,
        "name": "forward",
        "parameters": {
            "linear_density_g_m": 12.0,
            "future_knob": 1,
        },
    })
    assert "future_knob" in forward["unknown_parameter_keys"]
    assert "linear_density_g_m" in forward["known_parameter_keys"]

    # defaults.json should stay aligned with the default recipe parameters for
    # shared keys (excluding verbose_diagnostics which is not a recipe field).
    defaults = json.loads((ROOT / "defaults.json").read_text(encoding="utf-8"))
    default_recipe = recipe_mod.load_bundled_recipe("default")
    for key, value in default_recipe["parameters"].items():
        if key in defaults:
            assert defaults[key] == value, f"defaults.json mismatch for {key}"

    print(f"ADMM recipe checks passed ({len(bundled)} bundled recipes)")


if __name__ == "__main__":
    main()
