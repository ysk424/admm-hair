"""Blender-to-OptiX integration smoke test using a generated armature and Body."""
from __future__ import annotations

import pathlib
import importlib.util
import sys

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

from admm import blender_io, simulation  # noqa: E402


def parameters() -> dict:
    return {
        "fps": 24.0, "linear_density": 0.01, "gravity": [0.0, 0.0, -9.81],
        "global_damping": 0.05, "max_linear_velocity": 20.0,
        "joint_stiffness": 1.0e6, "bend_stiffness": 1.0e-3, "bend_damping": 0.1,
        "main_iterations": 8, "pinned_rods": 0, "rod_radius": 0.0008,
        "contact_margin": 0.0, "friction": 0.1, "restitution": 0.0,
        "contact_priority_passes": 8, "collision_backend": "BONE_GUIDED_OPTIX",
        "bone_sample_spacing": 0.01, "bone_hysteresis": 0.01,
        "prediction_distance": 0.01,
        "adaptive_substeps": True, "minimum_substeps": 4, "maximum_substeps": 64,
        "max_motion_per_substep": 0.002, "inactive_rod_threshold": 0.0001,
        "deterministic": True,
    }


def create_armature():
    bpy.ops.object.armature_add(enter_editmode=True, location=(0.001, 0.0, 0.0))
    armature = bpy.context.object
    armature.name = "BGRP_Test_Armature"
    bone = armature.data.edit_bones[0]
    bone.name = "BodyGuide"
    bone.head = (0.0, 0.0, -0.009)
    bone.tail = (0.0, 0.0, 0.009)
    bone.use_deform = True
    bpy.ops.object.mode_set(mode="OBJECT")
    return armature


def create_body(armature):
    scale = 0.01
    vertices = [
        (-scale, -scale, -scale), (scale, -scale, -scale),
        (scale, scale, -scale), (-scale, scale, -scale),
        (-scale, -scale, scale), (scale, -scale, scale),
        (scale, scale, scale), (-scale, scale, scale),
    ]
    triangles = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (3, 7, 6), (3, 6, 2),
        (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
    ]
    mesh = bpy.data.meshes.new("BGRP_Test_Body_Mesh")
    mesh.from_pydata(vertices, [], triangles)
    mesh.update()
    body = bpy.data.objects.new("BGRP_Test_Body", mesh)
    bpy.context.scene.collection.objects.link(body)
    modifier = body.modifiers.new("BGRP_Test_Armature", "ARMATURE")
    modifier.object = armature
    return body


def create_cached_clothes():
    mesh = bpy.data.meshes.new("BGRP_Test_Cached_Clothes_Mesh")
    mesh.from_pydata(
        [(-0.01, 0.0, -0.01), (0.01, 0.0, -0.01), (0.0, 0.0, 0.01)],
        [], [(0, 1, 2)],
    )
    mesh.update()
    clothes = bpy.data.objects.new("BGRP_Test_Cached_Clothes", mesh)
    bpy.context.scene.collection.objects.link(clothes)
    clothes.modifiers.new("BGRP_Test_Mesh_Cache", "MESH_CACHE")
    return clothes


def main() -> None:
    armature = create_armature()
    body_object = create_body(armature)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    body = blender_io.extract_mesh(body_object, depsgraph)
    guides = blender_io.extract_deform_bones(body_object, depsgraph)
    assert guides.armature_name == armature.name
    assert guides.names == ("BodyGuide",)
    np.testing.assert_allclose(guides.segments_world[0, :, 0], 0.001, atol=1.0e-7)

    cached_clothes = create_cached_clothes()
    cached_guides = blender_io.extract_deform_bones(
        cached_clothes, depsgraph, cache_fallback=body_object,
    )
    assert blender_io.has_mesh_cache_modifier(cached_clothes)
    assert cached_guides.armature_name == armature.name
    assert cached_guides.names == guides.names
    np.testing.assert_allclose(cached_guides.segments_world, guides.segments_world)

    native = simulation.load_native()
    points = np.asarray([
        [0.004, 0.0, -0.006], [0.004, 0.0, 0.0], [0.004, 0.0, 0.006],
    ], np.float32)
    offsets = np.asarray([0, 3], np.int32)
    empty_vertices = np.empty((0, 3), np.float32)
    empty_triangles = np.empty((0, 3), np.int32)
    empty_bones = np.empty((0, 2, 3), np.float32)
    solver = native.Simulator(
        points, offsets,
        body.vertices_world, body.triangles, guides.segments_world,
        empty_vertices, empty_triangles, empty_bones,
        parameters(),
    )
    result = dict(solver.project_initial(points[[0]]))
    diagnostics = dict(result["diagnostics"])
    assert diagnostics["body_contact_count"] > 0, diagnostics
    assert diagnostics["bone_guided_query_count"] > 0, diagnostics
    assert diagnostics["max_penetration"] <= 1.0e-4, diagnostics
    assert diagnostics["nan_inf_count"] == 0, diagnostics
    assert np.isfinite(result["points"]).all()
    print("ADMM Blender Armature -> Bone-Guided OptiX smoke test passed")


if __name__ == "__main__":
    main()
