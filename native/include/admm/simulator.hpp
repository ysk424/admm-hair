#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace admm {

enum class CollisionBackend : int {
    LegacyBvh = 0,
    BoneGuidedOptix = 1,
};

struct Parameters {
    float fps = 24.0f;
    float linear_density = 0.01f;
    float gravity[3] = {0.0f, 0.0f, -9.81f};
    float global_damping = 0.05f;
    float max_linear_velocity = 20.0f;
    float joint_stiffness = 1.0e6f;
    float bend_stiffness = 1.0e-3f;
    float bend_damping = 0.10f;
    int main_iterations = 8;
    // Leading segment count. P > 0 drives P + 1 particle points directly from
    // evaluated Curves; zero keeps one contact-yielding root target.
    int pinned_rods = 2;
    float rod_radius = 0.0008f;
    float contact_margin = 0.0f;
    float friction = 0.10f;
    float restitution = 0.0f;
    int contact_priority_passes = 8;
    CollisionBackend collision_backend = CollisionBackend::BoneGuidedOptix;
    float bone_sample_spacing = 0.01f;
    float bone_hysteresis = 0.01f;
    float prediction_distance = 0.01f;
    bool adaptive_substeps = true;
    int minimum_substeps = 4;
    int maximum_substeps = 64;
    float max_motion_per_substep = 0.002f;
    float inactive_rod_threshold = 0.0001f;
    bool deterministic = true;
};

struct Diagnostics {
    int substep_count = 0;
    int active_rod_count = 0;
    int inactive_rod_count = 0;
    int body_contact_count = 0;
    int clothes_contact_count = 0;
    float max_penetration = 0.0f;
    float max_joint_gap = 0.0f;
    float max_bend_error = 0.0f;
    float max_tangent_error = 0.0f;
    float max_collider_vertex_motion = 0.0f;
    float max_hair_center_motion = 0.0f;
    float max_output_center_error = 0.0f;
    int nan_inf_count = 0;
    int bvh_traversal_overflow_count = 0;
    std::uint64_t bone_guided_query_count = 0;
    bool substep_clamped = false;
};

struct Result {
    std::vector<float> points;
    Diagnostics diagnostics;
};

struct DeviceInfo {
    bool cuda_available = false;
    std::string name;
    std::string error;
    int compute_major = 0;
    int compute_minor = 0;
    std::uint64_t total_memory = 0;
};

class Simulator {
public:
    Simulator(
        const float* points, int point_count,
        const std::int32_t* curve_offsets, int curve_count,
        const float* body_vertices, int body_vertex_count,
        const std::int32_t* body_triangles, int body_triangle_count,
        const float* body_bones, int body_bone_count,
        const float* clothes_vertices, int clothes_vertex_count,
        const std::int32_t* clothes_triangles, int clothes_triangle_count,
        const float* clothes_bones, int clothes_bone_count,
        const Parameters& parameters);
    ~Simulator();

    Simulator(const Simulator&) = delete;
    Simulator& operator=(const Simulator&) = delete;

    // Pin targets hold `pinned_rods + 1` consecutive particle points per
    // strand in strand-major order.
    Result project_initial(const float* pin_targets, int pin_count);
    Result advance(
        float frame_dt,
        const float* pin_targets, int pin_count,
        const float* body_vertices, int body_vertex_count,
        const float* body_bones, int body_bone_count,
        const float* clothes_vertices, int clothes_vertex_count,
        const float* clothes_bones, int clothes_bone_count);
    void sync_display(const float* points, int point_count);
    Result reconcile_display(const float* pin_targets, int pin_count);

    int point_count() const;
    int curve_count() const;
    int rod_count() const;
    int pin_stride() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

DeviceInfo query_device_info();

}  // namespace admm
