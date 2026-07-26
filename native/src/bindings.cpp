#include "admm/simulator.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <stdexcept>
#include <string>

namespace py = pybind11;
using admm::Simulator;

namespace {

template <typename T>
py::array_t<T> require_array(const py::handle& value, const char* name, int dimensions) {
    if (!py::isinstance<py::array>(value)) {
        throw py::value_error(std::string(name) + " must be a NumPy array");
    }
    py::array array = py::reinterpret_borrow<py::array>(value);
    if (!array.dtype().is(py::dtype::of<T>())) {
        throw py::value_error(std::string(name) + " has an incorrect dtype");
    }
    if (array.ndim() != dimensions) {
        throw py::value_error(std::string(name) + " has an incorrect rank");
    }
    if ((array.flags() & py::array::c_style) == 0) {
        throw py::value_error(std::string(name) + " must be C-contiguous");
    }
    return py::reinterpret_borrow<py::array_t<T>>(array);
}

template <typename T>
T parameter(const py::dict& values, const char* name) {
    if (!values.contains(name)) {
        throw py::value_error(std::string("Missing native parameter: ") + name);
    }
    return py::cast<T>(values[name]);
}

admm::Parameters parse_parameters(const py::dict& values) {
    admm::Parameters p;
    p.fps = parameter<float>(values, "fps");
    p.linear_density = parameter<float>(values, "linear_density");
    const auto gravity = py::cast<std::vector<float>>(values["gravity"]);
    if (gravity.size() != 3) throw py::value_error("gravity must contain three values");
    std::memcpy(p.gravity, gravity.data(), sizeof(float) * 3);
    p.global_damping = parameter<float>(values, "global_damping");
    p.max_linear_velocity = parameter<float>(values, "max_linear_velocity");
    p.joint_stiffness = parameter<float>(values, "joint_stiffness");
    p.bend_stiffness = parameter<float>(values, "bend_stiffness");
    p.bend_damping = parameter<float>(values, "bend_damping");
    p.main_iterations = parameter<int>(values, "main_iterations");
    p.pinned_rods = parameter<int>(values, "pinned_rods");
    p.rod_radius = parameter<float>(values, "rod_radius");
    p.contact_margin = parameter<float>(values, "contact_margin");
    p.friction = parameter<float>(values, "friction");
    p.restitution = parameter<float>(values, "restitution");
    p.contact_priority_passes = parameter<int>(values, "contact_priority_passes");
    const std::string collision_backend = parameter<std::string>(values, "collision_backend");
    if (collision_backend == "LEGACY_BVH") {
        p.collision_backend = admm::CollisionBackend::LegacyBvh;
    } else if (collision_backend == "BONE_GUIDED_OPTIX") {
        p.collision_backend = admm::CollisionBackend::BoneGuidedOptix;
    } else {
        throw py::value_error("collision_backend must be LEGACY_BVH or BONE_GUIDED_OPTIX");
    }
    p.bone_sample_spacing = parameter<float>(values, "bone_sample_spacing");
    p.bone_hysteresis = parameter<float>(values, "bone_hysteresis");
    p.prediction_distance = parameter<float>(values, "prediction_distance");
    p.adaptive_substeps = parameter<bool>(values, "adaptive_substeps");
    p.minimum_substeps = parameter<int>(values, "minimum_substeps");
    p.maximum_substeps = parameter<int>(values, "maximum_substeps");
    p.max_motion_per_substep = parameter<float>(values, "max_motion_per_substep");
    p.inactive_rod_threshold = parameter<float>(values, "inactive_rod_threshold");
    p.deterministic = parameter<bool>(values, "deterministic");
    return p;
}

void require_xyz(const py::array& array, const char* name) {
    if (array.shape(1) != 3) throw py::value_error(std::string(name) + " must have shape [N, 3]");
}

void require_bones(const py::array& array, const char* name) {
    if (array.shape(1) != 2 || array.shape(2) != 3) {
        throw py::value_error(std::string(name) + " must have shape [N, 2, 3]");
    }
}

py::dict diagnostics_dict(const admm::Diagnostics& d) {
    py::dict value;
    value["substep_count"] = d.substep_count;
    value["active_rod_count"] = d.active_rod_count;
    value["inactive_rod_count"] = d.inactive_rod_count;
    value["body_contact_count"] = d.body_contact_count;
    value["clothes_contact_count"] = d.clothes_contact_count;
    value["max_penetration"] = d.max_penetration;
    value["max_joint_gap"] = d.max_joint_gap;
    value["max_bend_error"] = d.max_bend_error;
    value["max_tangent_error"] = d.max_tangent_error;
    value["max_collider_vertex_motion"] = d.max_collider_vertex_motion;
    value["max_hair_center_motion"] = d.max_hair_center_motion;
    value["max_output_center_error"] = d.max_output_center_error;
    value["nan_inf_count"] = d.nan_inf_count;
    value["bvh_traversal_overflow_count"] = d.bvh_traversal_overflow_count;
    value["bone_guided_query_count"] = d.bone_guided_query_count;
    value["substep_clamped"] = d.substep_clamped;
    return value;
}

py::dict result_dict(admm::Result&& result, int point_count) {
    py::array_t<float> points({static_cast<py::ssize_t>(point_count), py::ssize_t(3)});
    std::memcpy(points.mutable_data(), result.points.data(), result.points.size() * sizeof(float));
    py::dict value;
    value["points"] = std::move(points);
    value["diagnostics"] = diagnostics_dict(result.diagnostics);
    return value;
}

}  // namespace

PYBIND11_MODULE(_admm_native_0_1_0, module) {
    module.attr("__version__") = "0.1.0";
    module.doc() = "BGRP predictive particle ADMM CUDA hair solver";

    module.def("device_info", [] {
        const auto info = admm::query_device_info();
        py::dict value;
        value["cuda_available"] = info.cuda_available;
        value["name"] = info.name;
        value["error"] = info.error;
        value["compute_major"] = info.compute_major;
        value["compute_minor"] = info.compute_minor;
        value["total_memory"] = info.total_memory;
        value["native_version"] = "0.1.0";
        return value;
    });

    py::class_<Simulator>(module, "Simulator", py::module_local())
        .def(py::init([](
            py::handle points_value, py::handle offsets_value,
            py::handle body_vertices_value, py::handle body_triangles_value,py::handle body_bones_value,
            py::handle clothes_vertices_value, py::handle clothes_triangles_value,py::handle clothes_bones_value,
            const py::dict& parameters) {
            auto points = require_array<float>(points_value, "points", 2);
            auto offsets = require_array<std::int32_t>(offsets_value, "curve_offsets", 1);
            auto body_vertices = require_array<float>(body_vertices_value, "body_vertices", 2);
            auto body_triangles = require_array<std::int32_t>(body_triangles_value, "body_triangles", 2);
            auto body_bones = require_array<float>(body_bones_value, "body_bones", 3);
            auto clothes_vertices = require_array<float>(clothes_vertices_value, "clothes_vertices", 2);
            auto clothes_triangles = require_array<std::int32_t>(clothes_triangles_value, "clothes_triangles", 2);
            auto clothes_bones = require_array<float>(clothes_bones_value, "clothes_bones", 3);
            require_xyz(points, "points");
            require_xyz(body_vertices, "body_vertices");
            require_xyz(body_triangles, "body_triangles");
            require_bones(body_bones, "body_bones");
            require_xyz(clothes_vertices, "clothes_vertices");
            require_xyz(clothes_triangles, "clothes_triangles");
            require_bones(clothes_bones, "clothes_bones");
            if (offsets.size() < 2) throw py::value_error("curve_offsets must describe at least one strand");
            return std::make_unique<Simulator>(
                points.data(), static_cast<int>(points.shape(0)),
                offsets.data(), static_cast<int>(offsets.shape(0) - 1),
                body_vertices.data(), static_cast<int>(body_vertices.shape(0)),
                body_triangles.data(), static_cast<int>(body_triangles.shape(0)),
                body_bones.data(), static_cast<int>(body_bones.shape(0)),
                clothes_vertices.data(), static_cast<int>(clothes_vertices.shape(0)),
                clothes_triangles.data(), static_cast<int>(clothes_triangles.shape(0)),
                clothes_bones.data(), static_cast<int>(clothes_bones.shape(0)),
                parse_parameters(parameters));
        }))
        .def("project_initial", [](Simulator& self, py::handle pins_value) {
            auto pins = require_array<float>(pins_value, "pin_targets", 2);
            require_xyz(pins, "pin_targets");
            admm::Result result;
            {
                py::gil_scoped_release release;
                result = self.project_initial(pins.data(), static_cast<int>(pins.shape(0)));
            }
            return result_dict(std::move(result), self.point_count());
        })
        .def("advance", [](Simulator& self, float frame_dt, py::handle pins_value,
                           py::handle body_value,py::handle body_bones_value,
                           py::handle clothes_value,py::handle clothes_bones_value) {
            auto pins = require_array<float>(pins_value, "pin_targets", 2);
            auto body = require_array<float>(body_value, "body_vertices", 2);
            auto body_bones = require_array<float>(body_bones_value, "body_bones", 3);
            auto clothes = require_array<float>(clothes_value, "clothes_vertices", 2);
            auto clothes_bones = require_array<float>(clothes_bones_value, "clothes_bones", 3);
            require_xyz(pins, "pin_targets");
            require_xyz(body, "body_vertices");
            require_bones(body_bones, "body_bones");
            require_xyz(clothes, "clothes_vertices");
            require_bones(clothes_bones, "clothes_bones");
            admm::Result result;
            {
                py::gil_scoped_release release;
                result = self.advance(
                    frame_dt, pins.data(), static_cast<int>(pins.shape(0)),
                    body.data(), static_cast<int>(body.shape(0)),
                    body_bones.data(), static_cast<int>(body_bones.shape(0)),
                    clothes.data(), static_cast<int>(clothes.shape(0)),
                    clothes_bones.data(), static_cast<int>(clothes_bones.shape(0)));
            }
            return result_dict(std::move(result), self.point_count());
        })
        .def("sync_display", [](Simulator& self, py::handle points_value) {
            auto points = require_array<float>(points_value, "points", 2);
            require_xyz(points, "points");
            py::gil_scoped_release release;
            self.sync_display(points.data(), static_cast<int>(points.shape(0)));
        })
        .def("reconcile_display", [](Simulator& self, py::handle pins_value) {
            auto pins = require_array<float>(pins_value, "pin_targets", 2);
            require_xyz(pins, "pin_targets");
            admm::Result result;
            {
                py::gil_scoped_release release;
                result = self.reconcile_display(pins.data(), static_cast<int>(pins.shape(0)));
            }
            return result_dict(std::move(result), self.point_count());
        })
        .def_property_readonly("point_count", &Simulator::point_count)
        .def_property_readonly("curve_count", &Simulator::curve_count)
        .def_property_readonly("rod_count", &Simulator::rod_count)
        .def_property_readonly("pin_stride", &Simulator::pin_stride);
}
