"""Non-saving target-scene cache smoke test, intended for Blender's Python."""
from __future__ import annotations

import importlib.util
import pathlib
import shutil
import sys
import tempfile

import bpy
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


def main() -> None:
    settings = bpy.context.scene.admm_settings
    settings.hair = bpy.data.objects["Curves"]
    settings.body = bpy.data.objects["CC_Base_Body"]
    settings.clothes = bpy.data.objects["CLOTHES_001_ZOZO_CLOTH"]
    settings.start_frame = settings.end_frame = 1
    temporary = pathlib.Path(tempfile.mkdtemp(prefix="admm_blender_smoke_"))
    original_directory = admm.cache.cache_directory
    before = admm.blender_io.read_local_points(settings.hair).copy()
    try:
        admm.cache.cache_directory = lambda: temporary
        progress = list(admm.simulation.bake_generator(
            bpy.context, settings, admm.simulation.BakeController(),
        ))
        record = admm.cache.get_cache(settings.hair, settings)
        assert len(progress) == 1 and record is not None and record.has_frame(1)
        assert record.header["diagnostics"]["1"]["nan_inf_count"] == 0
        assert record.header["diagnostics"]["1"]["bvh_traversal_overflow_count"] == 0
    finally:
        admm.cache.clear_cache(settings.hair)
        admm.cache.cache_directory = original_directory
        shutil.rmtree(temporary, ignore_errors=True)
    assert np.array_equal(before, admm.blender_io.read_local_points(settings.hair))


if __name__ == "__main__":
    main()
