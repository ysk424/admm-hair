#pragma once

#include <cstdint>
#include <type_traits>

namespace bgrp {

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Triangle {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::uint32_t z = 0;
};

// A guide is the centre line of a deforming bone in world space. `id` is an
// application-owned stable identifier; the projector also reports the array
// index used for a query. Set enabled to zero to keep an entry without making
// it eligible for guide selection.
struct BoneSegment {
    Vec3 head{};
    Vec3 tail{};
    std::uint32_t id = 0;
    std::uint32_t enabled = 1;
};

struct Query {
    Vec3 point{};
    // The previous result's bone_index. The projector retains it while it is
    // within ProjectionOptions::bone_hysteresis of the nearest segment.
    std::int32_t previous_bone_index = -1;
    // Disabled entries return an Unknown result without selecting a guide or
    // tracing a ray. This keeps sparse batched solver passes GPU-resident.
    std::uint32_t enabled = 1;
};

enum class Visibility : std::int32_t {
    Unknown = 0,
    // The finite P -> B segment is unobstructed.
    BoneVisible = 1,
    // A mesh triangle blocks the finite P -> B segment.
    BoneOccluded = 2,
};

struct ProjectionOptions {
    // Desired gap from the hit surface along the bone-oriented outward normal.
    float clearance = 0.0f;
    // Self-intersection bias at both ends of finite rays.
    float ray_epsilon = 1.0e-4f;
    // Zero selects 1.25 times the mesh bounding-box diagonal.
    float max_projection_distance = 0.0f;
    // Keep the previous bone unless another centre line is this much closer.
    float bone_hysteresis = 0.01f;
    // Keep B away from branch endpoints by this world-space distance.
    float endpoint_inset = 0.005f;
    // Zero trusts a valid Query::previous_bone_index without rescanning all
    // bones. This is useful for repeated solver passes within one substep.
    std::uint32_t reselect_bones = 1;
};

struct Result {
    Visibility visibility = Visibility::Unknown;
    std::int32_t bone_index = -1;
    std::uint32_t bone_id = 0;
    std::int32_t primitive_index = -1;
    std::uint32_t has_surface = 0;

    Vec3 guide_point{};
    Vec3 surface_point{};
    Vec3 barycentric{};
    Vec3 outward_normal{};

    // Exact shell target S + clearance * n.
    Vec3 projected_point{};
    // Minimal normal-only correction of P when signed_separation < clearance.
    Vec3 corrected_point{};

    // dot(P - S, outward_normal). Negative values are on the bone-facing side.
    float signed_separation = 0.0f;
    float correction_distance = 0.0f;
    float ray_distance = 0.0f;
    std::uint32_t reserved = 0;
};

static_assert(std::is_trivially_copyable_v<Vec3>);
static_assert(std::is_trivially_copyable_v<Triangle>);
static_assert(std::is_trivially_copyable_v<BoneSegment>);
static_assert(std::is_trivially_copyable_v<Query>);
static_assert(std::is_trivially_copyable_v<Result>);

}  // namespace bgrp
