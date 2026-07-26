#include "device_shared.hpp"

#include <optix.h>
#include <optix_device.h>

#include <cfloat>
#include <cstdint>

namespace {

using bgrp::BoneSegment;
using bgrp::Query;
using bgrp::Result;
using bgrp::Triangle;
using bgrp::Vec3;
using bgrp::Visibility;

extern "C" {
__constant__ bgrp::detail::LaunchParams params;
}

struct TraceHit {
    int primitive = -1;
    float t = 0.0f;
    float u = 0.0f;
    float v = 0.0f;
};

struct GuideChoice {
    int index = -1;
    Vec3 point{};
    float distance_squared = FLT_MAX;
};

static __forceinline__ __device__ Vec3 add(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

static __forceinline__ __device__ Vec3 sub(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

static __forceinline__ __device__ Vec3 mul(Vec3 a, float value) {
    return {a.x * value, a.y * value, a.z * value};
}

static __forceinline__ __device__ float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static __forceinline__ __device__ Vec3 cross(Vec3 a, Vec3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

static __forceinline__ __device__ float length_squared(Vec3 value) {
    return dot(value, value);
}

static __forceinline__ __device__ Vec3 normalize_or(Vec3 value, Vec3 fallback) {
    const float squared = length_squared(value);
    if (!(squared > 1.0e-20f) || !isfinite(squared)) {
        return fallback;
    }
    return mul(value, rsqrtf(squared));
}

static __forceinline__ __device__ float clamp01(float value) {
    return fminf(1.0f, fmaxf(0.0f, value));
}

static __forceinline__ __device__ Vec3 closest_guide_point(
    Vec3 point, const BoneSegment& bone, float endpoint_inset, float& distance_squared) {
    const Vec3 axis = sub(bone.tail, bone.head);
    const float axis_squared = length_squared(axis);
    float t = 0.0f;
    if (axis_squared > 1.0e-20f) {
        t = clamp01(dot(sub(point, bone.head), axis) / axis_squared);
        const float axis_length = sqrtf(axis_squared);
        const float inset_fraction = endpoint_inset / axis_length;
        if (inset_fraction >= 0.5f) {
            t = 0.5f;
        } else if (inset_fraction > 0.0f) {
            t = fminf(1.0f - inset_fraction, fmaxf(inset_fraction, t));
        }
    }
    const Vec3 guide = add(bone.head, mul(axis, t));
    distance_squared = length_squared(sub(point, guide));
    return guide;
}

static __forceinline__ __device__ GuideChoice choose_guide(const Query& query) {
    const int previous = query.previous_bone_index;
    if (params.options.reselect_bones == 0 && previous >= 0 &&
        static_cast<std::uint32_t>(previous) < params.bone_count &&
        params.bones[previous].enabled != 0) {
        float previous_squared = FLT_MAX;
        const Vec3 previous_guide = closest_guide_point(
            query.point, params.bones[previous], params.options.endpoint_inset, previous_squared);
        return {previous, previous_guide, previous_squared};
    }

    GuideChoice best{};
    for (std::uint32_t index = 0; index < params.bone_count; ++index) {
        const BoneSegment& bone = params.bones[index];
        if (bone.enabled == 0) {
            continue;
        }
        float distance_squared = FLT_MAX;
        const Vec3 guide = closest_guide_point(
            query.point, bone, params.options.endpoint_inset, distance_squared);
        if (distance_squared < best.distance_squared ||
            (distance_squared == best.distance_squared && static_cast<int>(index) < best.index)) {
            best = {static_cast<int>(index), guide, distance_squared};
        }
    }

    if (best.index >= 0 && previous >= 0 &&
        static_cast<std::uint32_t>(previous) < params.bone_count &&
        params.bones[previous].enabled != 0) {
        float previous_squared = FLT_MAX;
        const Vec3 previous_guide = closest_guide_point(
            query.point, params.bones[previous], params.options.endpoint_inset, previous_squared);
        const float previous_distance = sqrtf(fmaxf(0.0f, previous_squared));
        const float best_distance = sqrtf(fmaxf(0.0f, best.distance_squared));
        if (previous_distance <= best_distance + params.options.bone_hysteresis) {
            best = {previous, previous_guide, previous_squared};
        }
    }
    return best;
}

static __forceinline__ __device__ TraceHit trace_mesh(
    Vec3 origin, Vec3 direction, float tmin, float tmax) {
    unsigned int primitive = 0xffffffffu;
    unsigned int t = __float_as_uint(0.0f);
    unsigned int u = __float_as_uint(0.0f);
    unsigned int v = __float_as_uint(0.0f);
    optixTrace(
        params.traversable,
        make_float3(origin.x, origin.y, origin.z),
        make_float3(direction.x, direction.y, direction.z),
        tmin,
        tmax,
        0.0f,
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_DISABLE_ANYHIT,
        0,
        1,
        0,
        primitive,
        t,
        u,
        v);
    TraceHit result{};
    result.primitive = primitive == 0xffffffffu ? -1 : static_cast<int>(primitive);
    result.t = __uint_as_float(t);
    result.u = __uint_as_float(u);
    result.v = __uint_as_float(v);
    return result;
}

static __forceinline__ __device__ void attach_surface(
    Result& result,
    Vec3 point,
    Vec3 guide,
    Vec3 ray_origin,
    Vec3 ray_direction,
    const TraceHit& hit) {
    if (hit.primitive < 0) {
        return;
    }
    const Triangle triangle = params.triangles[hit.primitive];
    const Vec3 a = params.vertices[triangle.x];
    const Vec3 b = params.vertices[triangle.y];
    const Vec3 c = params.vertices[triangle.z];
    const Vec3 surface = add(ray_origin, mul(ray_direction, hit.t));
    const Vec3 radial_fallback = normalize_or(sub(surface, guide), mul(ray_direction, -1.0f));
    Vec3 normal = normalize_or(cross(sub(b, a), sub(c, a)), radial_fallback);
    if (dot(normal, sub(surface, guide)) < 0.0f) {
        normal = mul(normal, -1.0f);
    }

    const float separation = dot(sub(point, surface), normal);
    const float correction = fmaxf(0.0f, params.options.clearance - separation);
    result.primitive_index = hit.primitive;
    result.has_surface = 1;
    result.surface_point = surface;
    result.barycentric = {1.0f - hit.u - hit.v, hit.u, hit.v};
    result.outward_normal = normal;
    result.projected_point = add(surface, mul(normal, params.options.clearance));
    result.corrected_point = add(point, mul(normal, correction));
    result.signed_separation = separation;
    result.correction_distance = correction;
    result.ray_distance = hit.t;
}

}  // namespace

extern "C" __global__ void __raygen__bgrp_project() {
    const std::uint32_t index = optixGetLaunchIndex().x;
    if (index >= params.query_count) {
        return;
    }

    const Query query = params.queries[index];
    Result result{};
    result.bone_index = -1;
    result.primitive_index = -1;
    result.corrected_point = query.point;
    result.projected_point = query.point;

    if (query.enabled == 0) {
        params.results[index] = result;
        return;
    }

    const GuideChoice guide = choose_guide(query);
    if (guide.index < 0) {
        params.results[index] = result;
        return;
    }

    result.bone_index = guide.index;
    result.bone_id = params.bones[guide.index].id;
    result.guide_point = guide.point;

    const Vec3 point_to_bone = sub(guide.point, query.point);
    const float guide_distance = sqrtf(fmaxf(0.0f, length_squared(point_to_bone)));
    const float epsilon = params.options.ray_epsilon;
    if (!(guide_distance > 2.0f * epsilon)) {
        params.results[index] = result;
        return;
    }

    const Vec3 inward = mul(point_to_bone, 1.0f / guide_distance);
    const TraceHit inward_hit = trace_mesh(
        query.point, inward, epsilon, guide_distance - epsilon);
    if (inward_hit.primitive >= 0) {
        result.visibility = Visibility::BoneOccluded;
        attach_surface(result, query.point, guide.point, query.point, inward, inward_hit);
        params.results[index] = result;
        return;
    }

    result.visibility = Visibility::BoneVisible;
    const Vec3 outward = mul(inward, -1.0f);
    const TraceHit outward_hit = trace_mesh(
        query.point, outward, epsilon, params.options.max_projection_distance);
    attach_surface(result, query.point, guide.point, query.point, outward, outward_hit);
    params.results[index] = result;
}

extern "C" __global__ void __miss__bgrp() {
    optixSetPayload_0(0xffffffffu);
}

extern "C" __global__ void __closesthit__bgrp() {
    const float2 barycentric = optixGetTriangleBarycentrics();
    optixSetPayload_0(optixGetPrimitiveIndex());
    optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_2(__float_as_uint(barycentric.x));
    optixSetPayload_3(__float_as_uint(barycentric.y));
}
