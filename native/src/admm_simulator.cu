#include "admm/common.cuh"
#include "admm/simulator.hpp"
#include "bgrp/bone_guided_ray_projection.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace admm {
namespace {

constexpr int kMaxCurvePoints = 64;
constexpr float kBoneEndpointInset = 0.005f;
constexpr float kBoneRayEpsilon = 1.0e-4f;
constexpr float kContactAuditTolerance = 1.0e-5f;

static_assert(sizeof(Vec3) == sizeof(bgrp::Vec3));
static_assert(alignof(Vec3) == alignof(bgrp::Vec3));

void cuda_check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::ostringstream stream;
        stream << operation << ": " << cudaGetErrorString(error);
        throw std::runtime_error(stream.str());
    }
}

void launch_check(const char* operation) {
    cuda_check(cudaGetLastError(), operation);
}

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t count) { allocate(count); }
    ~DeviceBuffer() { if (data_) cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept { swap(other); }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept { swap(other); return *this; }

    void allocate(std::size_t count) {
        if (data_) cuda_check(cudaFree(data_), "cudaFree");
        data_ = nullptr;
        count_ = count;
        if (count) cuda_check(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)), "cudaMalloc");
    }
    void upload(const T* source, std::size_t count) {
        if (count != count_) throw std::runtime_error("DeviceBuffer upload size mismatch");
        if (count) cuda_check(cudaMemcpy(data_, source, count * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    }
    void download(T* target, std::size_t count) const {
        if (count != count_) throw std::runtime_error("DeviceBuffer download size mismatch");
        if (count) cuda_check(cudaMemcpy(target, data_, count * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    }
    void zero() { if (count_) cuda_check(cudaMemset(data_, 0, count_ * sizeof(T)), "cudaMemset"); }
    void fill_bytes(int value) {
        if (count_) cuda_check(cudaMemset(data_, value, count_ * sizeof(T)), "cudaMemset");
    }
    void swap(DeviceBuffer& other) noexcept { std::swap(data_, other.data_); std::swap(count_, other.count_); }
    T* data() { return data_; }
    const T* data() const { return data_; }
    std::size_t size() const { return count_; }

private:
    T* data_ = nullptr;
    std::size_t count_ = 0;
};

Vec3 host_vec(const float* values, int index) {
    return {values[index * 3], values[index * 3 + 1], values[index * 3 + 2]};
}

bool finite_host_vec(Vec3 value) {
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

void require_finite_vectors(const float* values, int count, const char* name) {
    if (count < 0 || (count > 0 && values == nullptr)) {
        throw std::invalid_argument(std::string(name) + " pointer/count is invalid");
    }
    for (int i = 0; i < count; ++i) {
        if (!finite_host_vec(host_vec(values, i))) {
            throw std::invalid_argument(std::string(name) + " contains NaN or Inf");
        }
    }
}

std::vector<bgrp::BoneSegment> make_bones(const float* values, int count, const char* name) {
    if (count < 0 || (count > 0 && values == nullptr)) {
        throw std::invalid_argument(std::string(name) + " pointer/count is invalid");
    }
    require_finite_vectors(values, count * 2, name);
    std::vector<bgrp::BoneSegment> result(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const Vec3 head = host_vec(values, i * 2);
        const Vec3 tail = host_vec(values, i * 2 + 1);
        result[static_cast<std::size_t>(i)] = {
            {head.x, head.y, head.z}, {tail.x, tail.y, tail.z},
            static_cast<std::uint32_t>(i), length_squared(tail - head) > 1.0e-12f ? 1u : 0u,
        };
    }
    return result;
}

void validate_parameters(const Parameters& p) {
    const float scalars[] = {
        p.fps, p.linear_density, p.gravity[0], p.gravity[1], p.gravity[2], p.global_damping,
        p.max_linear_velocity, p.joint_stiffness, p.bend_stiffness,
        p.bend_damping, p.rod_radius, p.contact_margin, p.friction, p.restitution,
        p.max_motion_per_substep, p.inactive_rod_threshold, p.bone_sample_spacing,
        p.bone_hysteresis, p.prediction_distance,
    };
    for (float value : scalars) {
        if (!std::isfinite(value)) throw std::invalid_argument("Solver parameters contain NaN or Inf");
    }
    if (p.fps <= 0 || p.linear_density <= 0 || p.global_damping < 0 ||
        p.max_linear_velocity <= 0 ||
        p.joint_stiffness <= 0 || p.bend_stiffness <= 0 || p.bend_damping < 0 ||
        p.main_iterations < 1 || p.pinned_rods < 0 || p.rod_radius <= 0 ||
        p.contact_margin < 0 || p.friction < 0 || p.restitution < 0 || p.restitution > 1 ||
        p.contact_priority_passes < 0 || p.minimum_substeps < 1 ||
        p.maximum_substeps < p.minimum_substeps || p.max_motion_per_substep <= 0 ||
        p.inactive_rod_threshold < 0 || p.bone_sample_spacing <= 0 ||
        p.bone_hysteresis < 0 || p.prediction_distance <= 0 ||
        (p.collision_backend != CollisionBackend::LegacyBvh &&
         p.collision_backend != CollisionBackend::BoneGuidedOptix)) {
        throw std::invalid_argument("One or more solver parameters are outside their valid range");
    }
}

struct Particle {
    Vec3 position{};
    Vec3 previous_position{};
    Vec3 inertial_target{};  // ADMM global target y (mass-weighted)
    Vec3 velocity{};
    float inverse_mass = 0.0f;
    int curve = 0;
    int local_index = 0;
    int active = 0;
};

// Edge residual r = (x_b - x_a) - z + u  enters the AL term (ρ/2)||r||².
// Local projects z onto the stretch/bend manifold; dual ascent updates u.
struct SegmentConstraint {
    int a = 0;
    int b = 0;
    float rest_length = 0.0f;
    Vec3 z{};   // local edge target
    Vec3 u{};   // scaled dual (λ/ρ)
    int curve = 0;
    int local_index = 0;
    int active = 0;
};

struct BendConstraint {
    int a = 0;
    int b = 0;
    float rest_distance = 0.0f;
    Vec3 z{};
    Vec3 u{};
    int color = 0;
    int active = 0;
};

struct ColliderView {
    const Vec3* frame_start = nullptr;
    const Vec3* frame_end = nullptr;
    const Vec3* current = nullptr;
    const Int3* triangles = nullptr;
    int vertex_count = 0;
    int triangle_count = 0;
    float frame_dt = 0.0f;
    int role = 0;
};

__global__ void interpolate_vertices_kernel(
    const Vec3* start, const Vec3* end, Vec3* current, int count, float t) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) current[i] = start[i] + (end[i] - start[i]) * t;
}

__global__ void interpolate_bones_kernel(
    const bgrp::BoneSegment* start, const bgrp::BoneSegment* end,
    bgrp::BoneSegment* current, int count, float t) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    bgrp::BoneSegment value = start[i];
    value.head.x = start[i].head.x + (end[i].head.x - start[i].head.x) * t;
    value.head.y = start[i].head.y + (end[i].head.y - start[i].head.y) * t;
    value.head.z = start[i].head.z + (end[i].head.z - start[i].head.z) * t;
    value.tail.x = start[i].tail.x + (end[i].tail.x - start[i].tail.x) * t;
    value.tail.y = start[i].tail.y + (end[i].tail.y - start[i].tail.y) * t;
    value.tail.z = start[i].tail.z + (end[i].tail.z - start[i].tail.z) * t;
    current[i] = value;
}

class Collider {
public:
    Collider() = default;
    Collider(
        const float* vertices, int vertex_count,
        const std::int32_t* triangles, int triangle_count,
        const float* bones, int bone_count, int role, CollisionBackend backend)
        : vertex_count_(vertex_count), triangle_count_(triangle_count), role_(role), backend_(backend),
          host_vertices_(vertex_count > 0 ? static_cast<std::size_t>(vertex_count) : 0) {
        if (vertex_count < 0 || triangle_count < 0 || (triangle_count > 0 && triangles == nullptr)) {
            throw std::invalid_argument("Collider pointer/count is invalid");
        }
        require_finite_vectors(vertices, vertex_count, "Collider vertices");
        if (triangle_count == 0) return;
        if (vertex_count <= 0) throw std::invalid_argument("Collider triangles require vertices");
        for (int i = 0; i < vertex_count; ++i) host_vertices_[static_cast<std::size_t>(i)] = host_vec(vertices, i);

        std::vector<Int3> host_triangles(static_cast<std::size_t>(triangle_count));
        std::vector<bgrp::Triangle> optix_triangles(static_cast<std::size_t>(triangle_count));
        for (int i = 0; i < triangle_count; ++i) {
            const Int3 triangle{triangles[i * 3], triangles[i * 3 + 1], triangles[i * 3 + 2]};
            if (triangle.x < 0 || triangle.y < 0 || triangle.z < 0 ||
                triangle.x >= vertex_count || triangle.y >= vertex_count || triangle.z >= vertex_count) {
                throw std::invalid_argument("Collider triangle index is out of range");
            }
            host_triangles[static_cast<std::size_t>(i)] = triangle;
            optix_triangles[static_cast<std::size_t>(i)] = {
                static_cast<std::uint32_t>(triangle.x), static_cast<std::uint32_t>(triangle.y),
                static_cast<std::uint32_t>(triangle.z),
            };
        }

        d_start_.allocate(vertex_count);
        d_end_.allocate(vertex_count);
        d_current_.allocate(vertex_count);
        d_triangles_.allocate(triangle_count);
        d_start_.upload(host_vertices_.data(), host_vertices_.size());
        d_end_.upload(host_vertices_.data(), host_vertices_.size());
        d_current_.upload(host_vertices_.data(), host_vertices_.size());
        d_triangles_.upload(host_triangles.data(), host_triangles.size());

        if (bone_guided()) {
            host_bones_ = make_bones(bones, bone_count, "Collider bones");
            const bool has_enabled = std::any_of(
                host_bones_.begin(), host_bones_.end(),
                [](const bgrp::BoneSegment& bone) { return bone.enabled != 0; });
            if (!has_enabled) {
                throw std::invalid_argument(
                    "Bone-Guided OptiX collider requires at least one non-degenerate armature bone");
            }
            d_bones_start_.allocate(host_bones_.size());
            d_bones_end_.allocate(host_bones_.size());
            d_bones_current_.allocate(host_bones_.size());
            d_bones_start_.upload(host_bones_.data(), host_bones_.size());
            d_bones_end_.upload(host_bones_.data(), host_bones_.size());
            d_bones_current_.upload(host_bones_.data(), host_bones_.size());
            std::vector<bgrp::Vec3> optix_vertices(host_vertices_.size());
            for (std::size_t i = 0; i < host_vertices_.size(); ++i) {
                optix_vertices[i] = {host_vertices_[i].x, host_vertices_[i].y, host_vertices_[i].z};
            }
            projector_ = std::make_unique<bgrp::Projector>();
            projector_->set_mesh(optix_vertices, optix_triangles);
            projector_->set_bones(host_bones_);
        }
    }

    bool empty() const { return triangle_count_ == 0; }
    bool bone_guided() const { return backend_ == CollisionBackend::BoneGuidedOptix; }
    int role() const { return role_; }

    float upload_end_and_measure(const float* values, int count, const float* bones, int bone_count) {
        if (count != vertex_count_) throw std::invalid_argument("Animated collider vertex count changed");
        require_finite_vectors(values, count, "Animated collider vertices");
        if (empty()) return 0.0f;
        std::vector<Vec3> next(static_cast<std::size_t>(count));
        float maximum = 0.0f;
        for (int i = 0; i < count; ++i) {
            next[static_cast<std::size_t>(i)] = host_vec(values, i);
            maximum = std::max(maximum, length(next[static_cast<std::size_t>(i)] - host_vertices_[static_cast<std::size_t>(i)]));
        }
        host_vertices_ = next;
        d_end_.upload(next.data(), next.size());
        if (bone_guided()) {
            std::vector<bgrp::BoneSegment> next_bones = make_bones(bones, bone_count, "Animated collider bones");
            if (next_bones.size() != host_bones_.size()) {
                throw std::invalid_argument("Animated collider bone count changed");
            }
            for (std::size_t i = 0; i < next_bones.size(); ++i) {
                const Vec3 old_head{host_bones_[i].head.x, host_bones_[i].head.y, host_bones_[i].head.z};
                const Vec3 old_tail{host_bones_[i].tail.x, host_bones_[i].tail.y, host_bones_[i].tail.z};
                const Vec3 new_head{next_bones[i].head.x, next_bones[i].head.y, next_bones[i].head.z};
                const Vec3 new_tail{next_bones[i].tail.x, next_bones[i].tail.y, next_bones[i].tail.z};
                maximum = std::max({maximum, length(new_head - old_head), length(new_tail - old_tail)});
            }
            host_bones_ = std::move(next_bones);
            d_bones_end_.upload(host_bones_.data(), host_bones_.size());
        }
        return maximum;
    }

    void sample(float t) {
        if (empty()) return;
        const int block = 256;
        const int grid = (vertex_count_ + block - 1) / block;
        interpolate_vertices_kernel<<<grid, block>>>(
            d_start_.data(), d_end_.data(), d_current_.data(), vertex_count_, t);
        launch_check("interpolate collider vertices");
        if (bone_guided()) {
            const int bone_grid = (static_cast<int>(host_bones_.size()) + block - 1) / block;
            interpolate_bones_kernel<<<bone_grid, block>>>(
                d_bones_start_.data(), d_bones_end_.data(), d_bones_current_.data(),
                static_cast<int>(host_bones_.size()), t);
            launch_check("interpolate collider bones");
            projector_->update_mesh_device(
                reinterpret_cast<const bgrp::Vec3*>(d_current_.data()),
                static_cast<std::size_t>(vertex_count_), nullptr);
            projector_->update_bones_device(d_bones_current_.data(), host_bones_.size(), nullptr);
        }
    }

    void commit() {
        if (empty()) return;
        d_start_.swap(d_end_);
        if (bone_guided()) d_bones_start_.swap(d_bones_end_);
    }

    ColliderView view(float frame_dt) const {
        return {
            d_start_.data(), d_end_.data(), d_current_.data(), d_triangles_.data(),
            vertex_count_, triangle_count_, frame_dt, role_,
        };
    }

    void project(
        const bgrp::Query* queries, bgrp::Result* results, std::size_t count,
        const bgrp::ProjectionOptions& options) {
        if (!projector_) throw std::logic_error("Bone-Guided OptiX projector is unavailable");
        projector_->project_device(queries, results, count, nullptr, options);
    }

private:
    int vertex_count_ = 0;
    int triangle_count_ = 0;
    int role_ = 0;
    CollisionBackend backend_ = CollisionBackend::LegacyBvh;
    std::vector<Vec3> host_vertices_;
    std::vector<bgrp::BoneSegment> host_bones_;
    DeviceBuffer<Vec3> d_start_;
    DeviceBuffer<Vec3> d_end_;
    DeviceBuffer<Vec3> d_current_;
    DeviceBuffer<Int3> d_triangles_;
    DeviceBuffer<bgrp::BoneSegment> d_bones_start_;
    DeviceBuffer<bgrp::BoneSegment> d_bones_end_;
    DeviceBuffer<bgrp::BoneSegment> d_bones_current_;
    std::unique_ptr<bgrp::Projector> projector_;
};

struct ClosestResult {
    float distance_squared = FLT_MAX;
    Vec3 hair_point{};
    Vec3 surface_point{};
    Vec3 barycentric{1.0f, 0.0f, 0.0f};
    float segment_t = 0.0f;
    int triangle = -1;
};

__device__ Vec3 closest_point_triangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c, Vec3& barycentric) {
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) { barycentric = {1, 0, 0}; return a; }
    const Vec3 bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) { barycentric = {0, 1, 0}; return b; }
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / (d1 - d3);
        barycentric = {1.0f - v, v, 0};
        return a + v * ab;
    }
    const Vec3 cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) { barycentric = {0, 0, 1}; return c; }
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / (d2 - d6);
        barycentric = {1.0f - w, 0, w};
        return a + w * ac;
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && d4 - d3 >= 0.0f && d5 - d6 >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        barycentric = {0, 1.0f - w, w};
        return b + w * (c - b);
    }
    const float denominator = 1.0f / (va + vb + vc);
    const float v = vb * denominator;
    const float w = vc * denominator;
    barycentric = {1.0f - v - w, v, w};
    return a + v * ab + w * ac;
}

__device__ void closest_segments(
    Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2,
    float& s, float& t, Vec3& c1, Vec3& c2) {
    const Vec3 d1 = q1 - p1;
    const Vec3 d2 = q2 - p2;
    const Vec3 r = p1 - p2;
    const float a = dot(d1, d1);
    const float e = dot(d2, d2);
    const float f = dot(d2, r);
    if (a <= kEpsilon && e <= kEpsilon) { s = t = 0; c1 = p1; c2 = p2; return; }
    if (a <= kEpsilon) {
        s = 0;
        t = clampf(f / e, 0.0f, 1.0f);
    } else {
        const float c = dot(d1, r);
        if (e <= kEpsilon) {
            t = 0;
            s = clampf(-c / a, 0.0f, 1.0f);
        } else {
            const float b = dot(d1, d2);
            const float denominator = a * e - b * b;
            s = denominator != 0.0f ? clampf((b * f - c * e) / denominator, 0.0f, 1.0f) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) { t = 0.0f; s = clampf(-c / a, 0.0f, 1.0f); }
            else if (t > 1.0f) { t = 1.0f; s = clampf((b - c) / a, 0.0f, 1.0f); }
        }
    }
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
}

__device__ bool segment_triangle_intersection(
    Vec3 p, Vec3 q, Vec3 a, Vec3 b, Vec3 c, float& t, Vec3& barycentric) {
    const Vec3 direction = q - p;
    const Vec3 e1 = b - a;
    const Vec3 e2 = c - a;
    const Vec3 h = cross(direction, e2);
    const float determinant = dot(e1, h);
    if (fabsf(determinant) < 1.0e-10f) return false;
    const float inverse = 1.0f / determinant;
    const Vec3 s = p - a;
    const float u = inverse * dot(s, h);
    if (u < 0.0f || u > 1.0f) return false;
    const Vec3 qv = cross(s, e1);
    const float v = inverse * dot(direction, qv);
    if (v < 0.0f || u + v > 1.0f) return false;
    t = inverse * dot(e2, qv);
    if (t < 0.0f || t > 1.0f) return false;
    barycentric = {1.0f - u - v, u, v};
    return true;
}

__device__ ClosestResult segment_triangle_closest(
    Vec3 p, Vec3 q, Vec3 a, Vec3 b, Vec3 c, int triangle) {
    if (length_squared(cross(b - a, c - a)) <= 1.0e-24f) return {};
    ClosestResult result{};
    result.triangle = triangle;
    float hit_t = 0.0f;
    Vec3 hit_barycentric{};
    if (segment_triangle_intersection(p, q, a, b, c, hit_t, hit_barycentric)) {
        const Vec3 hit = p + (q - p) * hit_t;
        return {0.0f, hit, hit, hit_barycentric, hit_t, triangle};
    }
    Vec3 barycentric{};
    Vec3 surface = closest_point_triangle(p, a, b, c, barycentric);
    float squared = length_squared(p - surface);
    if (squared < result.distance_squared) result = {squared, p, surface, barycentric, 0.0f, triangle};
    surface = closest_point_triangle(q, a, b, c, barycentric);
    squared = length_squared(q - surface);
    if (squared < result.distance_squared) result = {squared, q, surface, barycentric, 1.0f, triangle};
    const Vec3 edge_a[3] = {a, b, c};
    const Vec3 edge_b[3] = {b, c, a};
    for (int edge = 0; edge < 3; ++edge) {
        float hair_t = 0.0f;
        float edge_t = 0.0f;
        Vec3 hair_point{};
        Vec3 surface_point{};
        closest_segments(p, q, edge_a[edge], edge_b[edge], hair_t, edge_t, hair_point, surface_point);
        squared = length_squared(hair_point - surface_point);
        const Vec3 edge_barycentric = edge == 0 ? Vec3{1.0f - edge_t, edge_t, 0.0f}
            : (edge == 1 ? Vec3{0.0f, 1.0f - edge_t, edge_t}
                         : Vec3{edge_t, 0.0f, 1.0f - edge_t});
        if (squared < result.distance_squared) {
            result = {squared, hair_point, surface_point, edge_barycentric, hair_t, triangle};
        }
    }
    return result;
}

__device__ ClosestResult query_closest(Vec3 a, Vec3 b, const ColliderView& collider) {
    ClosestResult best{};
    for (int triangle = 0; triangle < collider.triangle_count; ++triangle) {
        const Int3 ids = collider.triangles[triangle];
        const ClosestResult candidate = segment_triangle_closest(
            a, b, collider.current[ids.x], collider.current[ids.y], collider.current[ids.z], triangle);
        if (candidate.triangle >= 0 &&
            (candidate.distance_squared < best.distance_squared ||
             (candidate.distance_squared == best.distance_squared && candidate.triangle < best.triangle))) {
            best = candidate;
        }
    }
    return best;
}

__device__ bool ray_triangle_positive_x(Vec3 origin, Vec3 a, Vec3 b, Vec3 c) {
    const Vec3 direction{1, 0, 0};
    const Vec3 e1 = b - a;
    const Vec3 e2 = c - a;
    const Vec3 h = cross(direction, e2);
    const float determinant = dot(e1, h);
    if (fabsf(determinant) < 1.0e-10f) return false;
    const float inverse = 1.0f / determinant;
    const Vec3 s = origin - a;
    const float u = inverse * dot(s, h);
    if (u < 0.0f || u > 1.0f) return false;
    const Vec3 q = cross(s, e1);
    const float v = inverse * dot(direction, q);
    if (v < 0.0f || u + v > 1.0f) return false;
    return inverse * dot(e2, q) > 1.0e-7f;
}

__device__ bool body_inside(Vec3 origin, const ColliderView& collider) {
    origin.y += 1.0e-7f * (1.0f + fabsf(origin.x) * 0.03125f);
    origin.z += 1.7e-7f * (1.0f + fabsf(origin.y) * 0.015625f);
    int intersections = 0;
    for (int triangle = 0; triangle < collider.triangle_count; ++triangle) {
        const Int3 ids = collider.triangles[triangle];
        if (ray_triangle_positive_x(
                origin, collider.current[ids.x], collider.current[ids.y], collider.current[ids.z])) {
            ++intersections;
        }
    }
    return (intersections & 1) != 0;
}

__device__ Vec3 triangle_normal(const ColliderView& collider, int triangle) {
    const Int3 ids = collider.triangles[triangle];
    return normalize_or(
        cross(collider.current[ids.y] - collider.current[ids.x],
              collider.current[ids.z] - collider.current[ids.x]),
        {0, 0, 1});
}

__device__ Vec3 collider_velocity(
    const ColliderView& collider, int triangle, Vec3 barycentric) {
    if (collider.frame_dt <= 0.0f || triangle < 0 || triangle >= collider.triangle_count) return {};
    const Int3 ids = collider.triangles[triangle];
    const float inverse_dt = 1.0f / collider.frame_dt;
    const Vec3 va = (collider.frame_end[ids.x] - collider.frame_start[ids.x]) * inverse_dt;
    const Vec3 vb = (collider.frame_end[ids.y] - collider.frame_start[ids.y]) * inverse_dt;
    const Vec3 vc = (collider.frame_end[ids.z] - collider.frame_start[ids.z]) * inverse_dt;
    return va * barycentric.x + vb * barycentric.y + vc * barycentric.z;
}

__device__ Vec3 guided_surface_current(const ColliderView& collider, const bgrp::Result& result) {
    if (result.primitive_index < 0 || result.primitive_index >= collider.triangle_count) return {};
    const Int3 ids = collider.triangles[result.primitive_index];
    return collider.current[ids.x] * result.barycentric.x +
           collider.current[ids.y] * result.barycentric.y +
           collider.current[ids.z] * result.barycentric.z;
}

__device__ Vec3 result_normal(const bgrp::Result& result) {
    return {result.outward_normal.x, result.outward_normal.y, result.outward_normal.z};
}

__device__ Vec3 result_surface(const bgrp::Result& result) {
    return {result.surface_point.x, result.surface_point.y, result.surface_point.z};
}

__device__ float sample_fraction(int sample, int begin, int end) {
    const int intervals = end - begin - 1;
    return intervals > 0 ? static_cast<float>(sample - begin) / static_cast<float>(intervals) : 0.0f;
}

__device__ void mark_contact(
    int segment_index, int role, int* seen_body, int* seen_clothes,
    DeviceDiagnostics* diagnostics) {
    int* seen = role == 1 ? seen_body : seen_clothes;
    if (atomicExch(&seen[segment_index], 1) == 0) {
        atomicAdd(role == 1 ? &diagnostics->body_contacts : &diagnostics->clothes_contacts, 1);
    }
}

__device__ bool solve_segment_plane(
    Particle& a, Particle& b, float t, Vec3 normal, Vec3 surface, float clearance) {
    const float wa = a.inverse_mass;
    const float wb = b.inverse_mass;
    const float a_weight = 1.0f - t;
    const float b_weight = t;
    const Vec3 point = a.position * a_weight + b.position * b_weight;
    const float constraint = dot(point - surface, normal) - clearance;
    if (!(constraint < 0.0f)) return false;
    const float denominator = wa * a_weight * a_weight + wb * b_weight * b_weight;
    if (!(denominator > kEpsilon)) return true;
    const float delta_lambda = -constraint / denominator;
    a.position += normal * (wa * a_weight * delta_lambda);
    b.position += normal * (wb * b_weight * delta_lambda);
    return true;
}

__global__ void reset_constraint_duals_kernel(
    SegmentConstraint* segments, int segment_count, BendConstraint* bends, int bend_count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < segment_count) {
        segments[i].z = {};
        segments[i].u = {};
    }
    if (i < bend_count) {
        bends[i].z = {};
        bends[i].u = {};
    }
}

__global__ void integrate_particles_kernel(
    Particle* particles, int count, float dt, Vec3 gravity, float damping, float maximum_velocity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Particle& particle = particles[i];
    particle.previous_position = particle.position;
    if (!particle.active || !(particle.inverse_mass > 0.0f)) {
        particle.inertial_target = particle.position;
        return;
    }
    particle.velocity += gravity * dt;
    particle.velocity = particle.velocity * (1.0f / (1.0f + damping * dt));
    const float speed = length(particle.velocity);
    if (speed > maximum_velocity) particle.velocity = particle.velocity * (maximum_velocity / speed);
    particle.position += particle.velocity * dt;
    particle.inertial_target = particle.position;
}

// Local manifold projection for an edge vector.
// High stiffness → hard rest length (DER-style inextensibility).
// Lower stiffness → soft radial compromise with penalty ρ.
__device__ Vec3 project_edge_length(Vec3 p, float rest, float stiffness, float rho) {
    const float distance = length(p);
    if (!(distance > kEpsilon)) {
        return Vec3(rest, 0.0f, 0.0f);
    }
    const float k = fmaxf(stiffness, 0.0f);
    const float penalty = fmaxf(rho, kEpsilon);
    float target = rest;
    // Soft only when material stiffness is not dominant over the AL penalty.
    if (k < 1.0e5f) {
        target = (penalty * distance + k * rest) / (penalty + k);
    }
    return p * (target / distance);
}

__global__ void admm_local_stretch_kernel(
    const Particle* particles, SegmentConstraint* segments, int segment_count,
    float stiffness, float rho) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= segment_count) return;
    SegmentConstraint& constraint = segments[i];
    if (!constraint.active) return;
    const Vec3 xa = particles[constraint.a].position;
    const Vec3 xb = particles[constraint.b].position;
    const Vec3 p = (xb - xa) + constraint.u;
    constraint.z = project_edge_length(p, constraint.rest_length, stiffness, rho);
}

__global__ void admm_local_bend_kernel(
    const Particle* particles, BendConstraint* bends, int bend_count,
    float stiffness, float rho) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= bend_count) return;
    BendConstraint& constraint = bends[i];
    if (!constraint.active) return;
    const Vec3 xa = particles[constraint.a].position;
    const Vec3 xb = particles[constraint.b].position;
    const Vec3 p = (xb - xa) + constraint.u;
    constraint.z = project_edge_length(p, constraint.rest_distance, stiffness, rho);
}

__global__ void clear_global_accumulators_kernel(
    Vec3* rhs, float* weight, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    rhs[i] = {};
    weight[i] = 0.0f;
}

// Consensus global: each edge votes for endpoint positions that realize
// desired edge d = z − u about the current midpoint (stable Jacobi form).
__device__ void accumulate_edge_vote(
    int a, int b, Vec3 xa, Vec3 xb, Vec3 d, float rho, Vec3* rhs, float* weight) {
    const Vec3 mid = (xa + xb) * 0.5f;
    const Vec3 a_target = mid - d * 0.5f;
    const Vec3 b_target = mid + d * 0.5f;
    atomicAdd(&rhs[a].x, rho * a_target.x);
    atomicAdd(&rhs[a].y, rho * a_target.y);
    atomicAdd(&rhs[a].z, rho * a_target.z);
    atomicAdd(&weight[a], rho);
    atomicAdd(&rhs[b].x, rho * b_target.x);
    atomicAdd(&rhs[b].y, rho * b_target.y);
    atomicAdd(&rhs[b].z, rho * b_target.z);
    atomicAdd(&weight[b], rho);
}

__global__ void admm_accumulate_stretch_kernel(
    const Particle* particles, const SegmentConstraint* segments, int segment_count,
    Vec3* rhs, float* weight, float rho) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= segment_count) return;
    const SegmentConstraint& c = segments[i];
    if (!c.active) return;
    accumulate_edge_vote(
        c.a, c.b, particles[c.a].position, particles[c.b].position,
        c.z - c.u, rho, rhs, weight);
}

__global__ void admm_accumulate_bend_kernel(
    const Particle* particles, const BendConstraint* bends, int bend_count,
    Vec3* rhs, float* weight, float rho) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= bend_count) return;
    const BendConstraint& c = bends[i];
    if (!c.active) return;
    accumulate_edge_vote(
        c.a, c.b, particles[c.a].position, particles[c.b].position,
        c.z - c.u, rho, rhs, weight);
}

__global__ void admm_apply_global_kernel(
    Particle* particles, const Vec3* rhs, const float* weight, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Particle& p = particles[i];
    // Kinematic pins / inactive particles keep the position already written
    // (pin targets, collapsed tails). Do not pull them to inertial_target.
    if (!p.active || !(p.inverse_mass > 0.0f)) return;
    const float mass = 1.0f / p.inverse_mass;
    const float denom = mass + weight[i];
    if (!(denom > kEpsilon)) return;
    p.position = (p.inertial_target * mass + rhs[i]) / denom;
}

// Dual ascent with mild under-relaxation to keep single-precision duals bounded.
constexpr float kDualRelaxation = 0.85f;

__global__ void admm_dual_stretch_kernel(
    const Particle* particles, SegmentConstraint* segments, int segment_count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= segment_count) return;
    SegmentConstraint& c = segments[i];
    if (!c.active) return;
    const Vec3 edge = particles[c.b].position - particles[c.a].position;
    c.u += (edge - c.z) * kDualRelaxation;
}

__global__ void admm_dual_bend_kernel(
    const Particle* particles, BendConstraint* bends, int bend_count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= bend_count) return;
    BendConstraint& c = bends[i];
    if (!c.active) return;
    const Vec3 edge = particles[c.b].position - particles[c.a].position;
    c.u += (edge - c.z) * kDualRelaxation;
}

// Feasible stretch projection (colored) after the dual step. For high stiffness
// this is the inextensible local manifold projection used by DER-style ADMM.
__global__ void admm_hard_stretch_kernel(
    Particle* particles, const SegmentConstraint* segments, int segment_count, int color) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= segment_count) return;
    const SegmentConstraint& c = segments[i];
    if (!c.active || (c.local_index & 1) != color) return;
    Particle& a = particles[c.a];
    Particle& b = particles[c.b];
    const Vec3 delta = b.position - a.position;
    const float distance = length(delta);
    if (!(distance > kEpsilon)) return;
    const float wa = a.inverse_mass;
    const float wb = b.inverse_mass;
    const float denom = wa + wb;
    if (!(denom > kEpsilon)) return;
    const float correction = (distance - c.rest_length) / denom;
    const Vec3 normal = delta / distance;
    a.position += normal * (wa * correction);
    b.position -= normal * (wb * correction);
}

__global__ void admm_soft_bend_kernel(
    Particle* particles, const BendConstraint* bends, int bend_count, int color,
    float stiffness, float rho) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= bend_count) return;
    const BendConstraint& c = bends[i];
    if (!c.active || c.color != color) return;
    Particle& a = particles[c.a];
    Particle& b = particles[c.b];
    const Vec3 delta = b.position - a.position;
    const float distance = length(delta);
    if (!(distance > kEpsilon)) return;
    const float wa = a.inverse_mass;
    const float wb = b.inverse_mass;
    const float denom = wa + wb;
    if (!(denom > kEpsilon)) return;
    const float k = fmaxf(stiffness, 0.0f);
    const float penalty = fmaxf(rho, kEpsilon);
    // Blend of hard rest chord and current length via k vs ρ.
    const float target = (penalty * distance + k * c.rest_distance) / (penalty + k);
    const float correction = (distance - target) / denom;
    const Vec3 normal = delta / distance;
    a.position += normal * (wa * correction);
    b.position -= normal * (wb * correction);
}

__global__ void enforce_pin_targets_kernel(
    Particle* particles, const int* point_offsets, const Vec3* pins_start, const Vec3* pins_end,
    int curve_count, int pin_stride, int pinned_rods, float frame_t) {
    const int curve = blockIdx.x * blockDim.x + threadIdx.x;
    if (curve >= curve_count) return;
    const int begin = point_offsets[curve];
    const int count = point_offsets[curve + 1] - begin;
    const int driven_points = pinned_rods > 0 ? min(pin_stride, count) : 1;
    for (int local = 0; local < driven_points; ++local) {
        const int slot = curve * pin_stride + local;
        particles[begin + local].position =
            pins_start[slot] + (pins_end[slot] - pins_start[slot]) * frame_t;
    }
}

__global__ void prepare_guided_queries_kernel(
    const Particle* particles, const SegmentConstraint* segments, int segment_count,
    const int* sample_offsets, const int* previous_bones, bgrp::Query* queries,
    DeviceDiagnostics* diagnostics) {
    const int segment_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (segment_index >= segment_count) return;
    const SegmentConstraint& segment = segments[segment_index];
    const int begin = sample_offsets[segment_index];
    const int end = sample_offsets[segment_index + 1];
    const Vec3 a = particles[segment.a].position;
    const Vec3 b = particles[segment.b].position;
    for (int sample = begin; sample < end; ++sample) {
        const float t = sample_fraction(sample, begin, end);
        const Vec3 point = a + (b - a) * t;
        queries[sample].point = {point.x, point.y, point.z};
        queries[sample].previous_bone_index = previous_bones[sample];
        queries[sample].enabled = segment.active ? 1u : 0u;
    }
    if (segment.active && end > begin) {
        atomicAdd(&diagnostics->bone_guided_queries,
                  static_cast<unsigned long long>(end - begin));
    }
}

__global__ void remember_guided_bones_kernel(
    const bgrp::Result* results, int* previous_bones, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && results[i].bone_index >= 0) previous_bones[i] = results[i].bone_index;
}

__global__ void solve_guided_contacts_kernel(
    Particle* particles, const SegmentConstraint* segments, int segment_count,
    const int* sample_offsets, const bgrp::Result* results, ColliderView collider,
    float clearance, float prediction_distance, int predictive, int color,
    int* seen_body, int* seen_clothes, DeviceDiagnostics* diagnostics) {
    const int segment_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (segment_index >= segment_count) return;
    const SegmentConstraint& segment = segments[segment_index];
    if (!segment.active || (segment.local_index & 1) != color) return;
    const int begin = sample_offsets[segment_index];
    const int end = sample_offsets[segment_index + 1];
    int best_sample = -1;
    float best_constraint = 0.0f;
    Vec3 best_normal{};
    Vec3 best_surface{};
    float best_t = 0.0f;
    for (int sample = begin; sample < end; ++sample) {
        const bgrp::Result& result = results[sample];
        if (result.has_surface == 0 || result.primitive_index < 0 ||
            result.signed_separation > clearance + prediction_distance) continue;
        const float t = sample_fraction(sample, begin, end);
        Vec3 normal = result_normal(result);
        Vec3 surface = result_surface(result);
        if (predictive != 0) {
            surface = guided_surface_current(collider, result);
            Vec3 end_normal = triangle_normal(collider, result.primitive_index);
            if (dot(end_normal, normal) < 0.0f) end_normal = -end_normal;
            normal = end_normal;
        }
        const Vec3 point = particles[segment.a].position * (1.0f - t) +
                           particles[segment.b].position * t;
        const float value = dot(point - surface, normal) - clearance;
        if (value < best_constraint) {
            best_constraint = value;
            best_sample = sample;
            best_normal = normal;
            best_surface = surface;
            best_t = t;
        }
    }
    if (best_sample < 0) return;
    Particle& a = particles[segment.a];
    Particle& b = particles[segment.b];
    if (solve_segment_plane(a, b, best_t, best_normal, best_surface, clearance)) {
        mark_contact(segment_index, collider.role, seen_body, seen_clothes, diagnostics);
    }
}

__global__ void solve_legacy_contacts_kernel(
    Particle* particles, const SegmentConstraint* segments, int segment_count,
    ColliderView collider, float clearance, int color,
    int* seen_body, int* seen_clothes, DeviceDiagnostics* diagnostics) {
    const int segment_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (segment_index >= segment_count) return;
    const SegmentConstraint& segment = segments[segment_index];
    if (!segment.active || (segment.local_index & 1) != color || collider.triangle_count == 0) return;
    Particle& a = particles[segment.a];
    Particle& b = particles[segment.b];
    const ClosestResult hit = query_closest(a.position, b.position, collider);
    if (hit.triangle < 0) return;
    const float distance = sqrtf(fmaxf(0.0f, hit.distance_squared));
    const bool inside = collider.role == 1 && body_inside(hit.hair_point, collider);
    const float penetration = inside ? clearance + distance : clearance - distance;
    if (!(penetration > 0.0f)) return;
    Vec3 normal = triangle_normal(collider, hit.triangle);
    if (!inside) {
        const Vec3 separation = hit.hair_point - hit.surface_point;
        if (length_squared(separation) > 1.0e-16f) normal = normalize_or(separation, normal);
        else {
            const Vec3 previous = a.previous_position * (1.0f - hit.segment_t) +
                                  b.previous_position * hit.segment_t;
            if (dot(previous - hit.surface_point, normal) < 0.0f) normal = -normal;
        }
    }
    if (solve_segment_plane(a, b, hit.segment_t, normal, hit.surface_point, clearance)) {
        mark_contact(segment_index, collider.role, seen_body, seen_clothes, diagnostics);
    }
}

__global__ void reconstruct_velocities_kernel(
    Particle* particles, int count, float dt, float maximum_velocity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Particle& particle = particles[i];
    if (!particle.active || !(dt > 0.0f)) { particle.velocity = {}; return; }
    particle.velocity = (particle.position - particle.previous_position) / dt;
    const float speed = length(particle.velocity);
    if (speed > maximum_velocity) particle.velocity = particle.velocity * (maximum_velocity / speed);
}

__device__ void apply_contact_velocity(
    Particle& a, Particle& b, float t, Vec3 normal, Vec3 surface_velocity,
    float friction, float restitution) {
    const float aw = 1.0f - t;
    const float bw = t;
    const float denominator = a.inverse_mass * aw * aw + b.inverse_mass * bw * bw;
    if (!(denominator > kEpsilon)) return;
    Vec3 relative = a.velocity * aw + b.velocity * bw - surface_velocity;
    const float normal_speed = dot(relative, normal);
    if (normal_speed < 0.0f) {
        const float impulse = -(1.0f + restitution) * normal_speed / denominator;
        a.velocity += normal * (a.inverse_mass * aw * impulse);
        b.velocity += normal * (b.inverse_mass * bw * impulse);
    }
    relative = a.velocity * aw + b.velocity * bw - surface_velocity;
    const Vec3 tangent = relative - normal * dot(relative, normal);
    const float tangent_speed = length(tangent);
    if (tangent_speed > kEpsilon && friction > 0.0f) {
        const Vec3 tangent_direction = tangent / tangent_speed;
        const float impulse = -clampf(friction, 0.0f, 1.0f) * tangent_speed / denominator;
        a.velocity += tangent_direction * (a.inverse_mass * aw * impulse);
        b.velocity += tangent_direction * (b.inverse_mass * bw * impulse);
    }
}

__global__ void filter_guided_contact_velocities_kernel(
    Particle* particles, const SegmentConstraint* segments, int segment_count,
    const int* sample_offsets, const bgrp::Result* results, ColliderView collider,
    float clearance, float friction, float restitution, int color) {
    const int segment_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (segment_index >= segment_count) return;
    const SegmentConstraint& segment = segments[segment_index];
    if (!segment.active || (segment.local_index & 1) != color) return;
    const int begin = sample_offsets[segment_index];
    const int end = sample_offsets[segment_index + 1];
    int best = -1;
    float separation = FLT_MAX;
    for (int sample = begin; sample < end; ++sample) {
        const bgrp::Result& result = results[sample];
        if (result.has_surface != 0 && result.signed_separation < separation) {
            separation = result.signed_separation;
            best = sample;
        }
    }
    if (best < 0 || separation > clearance + kContactAuditTolerance) return;
    const bgrp::Result& result = results[best];
    const float t = sample_fraction(best, begin, end);
    const Vec3 normal = result_normal(result);
    const Vec3 surface_velocity = collider_velocity(
        collider, result.primitive_index,
        {result.barycentric.x, result.barycentric.y, result.barycentric.z});
    apply_contact_velocity(
        particles[segment.a], particles[segment.b], t, normal, surface_velocity,
        friction, restitution);
}

__global__ void zero_particle_velocities_kernel(Particle* particles, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        particles[i].velocity = {};
        particles[i].previous_position = particles[i].position;
    }
}

__global__ void collapse_inactive_tails_kernel(
    Particle* particles, const int* point_offsets, int curve_count) {
    const int curve = blockIdx.x * blockDim.x + threadIdx.x;
    if (curve >= curve_count) return;
    const int begin = point_offsets[curve];
    const int end = point_offsets[curve + 1];
    int tip = begin;
    for (int point = begin; point < end; ++point) {
        if (particles[point].active) tip = point;
        else {
            particles[point].position = particles[tip].position;
            particles[point].previous_position = particles[tip].previous_position;
            particles[point].velocity = particles[tip].velocity;
        }
    }
}

__global__ void sync_display_particles_kernel(
    Particle* particles, const Vec3* displayed, int count, int pinned_rods) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Particle& particle = particles[i];
    if (!particle.active || (pinned_rods > 0 && particle.local_index <= pinned_rods)) return;
    particle.position = displayed[i];
    particle.previous_position = displayed[i];
}

__global__ void reset_final_metrics_kernel(DeviceDiagnostics* diagnostics) {
    diagnostics->max_penetration_bits = 0;
    diagnostics->max_joint_gap_bits = 0;
    diagnostics->max_bend_error_bits = 0;
    diagnostics->max_tangent_error_bits = 0;
    diagnostics->max_output_center_error_bits = 0;
}

__global__ void audit_constraints_kernel(
    const Particle* particles, const SegmentConstraint* segments, int segment_count,
    const BendConstraint* bends, int bend_count, DeviceDiagnostics* diagnostics) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < segment_count && segments[i].active) {
        const SegmentConstraint& segment = segments[i];
        const float error = fabsf(length(particles[segment.b].position - particles[segment.a].position) -
                                  segment.rest_length);
        atomic_max_positive(&diagnostics->max_joint_gap_bits, error);
    }
    if (i < bend_count && bends[i].active) {
        const BendConstraint& bend = bends[i];
        const float error = fabsf(length(particles[bend.b].position - particles[bend.a].position) -
                                  bend.rest_distance);
        atomic_max_positive(&diagnostics->max_bend_error_bits, error);
    }
}

__global__ void audit_guided_contacts_kernel(
    const Particle* particles, const SegmentConstraint* segments, int segment_count,
    const int* sample_offsets, const bgrp::Result* results, float clearance,
    DeviceDiagnostics* diagnostics) {
    const int segment_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (segment_index >= segment_count || !segments[segment_index].active) return;
    const SegmentConstraint& segment = segments[segment_index];
    const Vec3 axis = normalize_or(
        particles[segment.b].position - particles[segment.a].position, {0, 0, 1});
    const int begin = sample_offsets[segment_index];
    const int end = sample_offsets[segment_index + 1];
    for (int sample = begin; sample < end; ++sample) {
        const bgrp::Result& result = results[sample];
        if (result.has_surface == 0) continue;
        atomic_max_positive(&diagnostics->max_penetration_bits, result.correction_distance);
        if (result.signed_separation <= clearance + kContactAuditTolerance) {
            const float normal_component = clampf(fabsf(dot(axis, result_normal(result))), 0.0f, 1.0f);
            atomic_max_positive(&diagnostics->max_tangent_error_bits,
                                asinf(normal_component) * 180.0f / kPi);
        }
    }
}

__global__ void audit_legacy_contacts_kernel(
    const Particle* particles, const SegmentConstraint* segments, int segment_count,
    ColliderView collider, float clearance, DeviceDiagnostics* diagnostics) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= segment_count || !segments[i].active || collider.triangle_count == 0) return;
    const SegmentConstraint& segment = segments[i];
    const ClosestResult hit = query_closest(
        particles[segment.a].position, particles[segment.b].position, collider);
    if (hit.triangle < 0) return;
    const float distance = sqrtf(fmaxf(0.0f, hit.distance_squared));
    const bool inside = collider.role == 1 && body_inside(hit.hair_point, collider);
    const float penetration = inside ? clearance + distance : clearance - distance;
    if (penetration > 0.0f) atomic_max_positive(&diagnostics->max_penetration_bits, penetration);
}

__global__ void finite_particles_kernel(
    const Particle* particles, int count, DeviceDiagnostics* diagnostics) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Particle& particle = particles[i];
    if (!isfinite(particle.position.x) || !isfinite(particle.position.y) ||
        !isfinite(particle.position.z) || !isfinite(particle.velocity.x) ||
        !isfinite(particle.velocity.y) || !isfinite(particle.velocity.z)) {
        atomicAdd(&diagnostics->nan_inf, 1);
    }
}

__global__ void copy_positions_kernel(
    const Particle* particles, Vec3* positions, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) positions[i] = particles[i].position;
}

__global__ void maximum_speed_kernel(
    const Particle* particles, int count, unsigned int* maximum_bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && particles[i].active) {
        atomic_max_positive(maximum_bits, length(particles[i].velocity));
    }
}

__global__ void maximum_vector_delta_kernel(
    const Vec3* a, const Vec3* b, int count, unsigned int* maximum_bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) atomic_max_positive(maximum_bits, length(b[i] - a[i]));
}

__global__ void maximum_particle_delta_kernel(
    const Particle* particles, const Vec3* start, int count, unsigned int* maximum_bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && particles[i].active) {
        atomic_max_positive(maximum_bits, length(particles[i].position - start[i]));
    }
}

struct BoneGuidedBuffers {
    DeviceBuffer<bgrp::Query> queries;
    DeviceBuffer<bgrp::Result> start_results;
    DeviceBuffer<bgrp::Result> end_results;
    DeviceBuffer<int> previous_bones;

    void allocate(std::size_t count) {
        queries.allocate(count);
        start_results.allocate(count);
        end_results.allocate(count);
        previous_bones.allocate(count);
        previous_bones.fill_bytes(0xff);
    }
};

__global__ void set_previous_positions_kernel(Particle* particles, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) particles[i].previous_position = particles[i].position;
}

}  // namespace

struct Simulator::Impl {
    Parameters parameters;
    int point_count = 0;
    int curve_count = 0;
    int rod_count = 0;
    int bend_count = 0;
    int active_rods = 0;
    int pin_stride = 1;
    std::size_t sample_count = 0;
    float last_hair_motion = 0.0f;

    std::vector<int> point_offsets;
    std::vector<int> sample_offsets;
    DeviceBuffer<Particle> particles;
    DeviceBuffer<SegmentConstraint> segments;
    DeviceBuffer<BendConstraint> bends;
    DeviceBuffer<int> d_point_offsets;
    DeviceBuffer<int> d_sample_offsets;
    DeviceBuffer<Vec3> roots_start;
    DeviceBuffer<Vec3> roots_end;
    DeviceBuffer<Vec3> output_points;
    DeviceBuffer<Vec3> sync_points;
    DeviceBuffer<Vec3> frame_start_positions;
    DeviceBuffer<Vec3> global_rhs;
    DeviceBuffer<float> global_weight;
    DeviceBuffer<int> seen_body_contacts;
    DeviceBuffer<int> seen_clothes_contacts;
    DeviceBuffer<DeviceDiagnostics> device_diagnostics;
    DeviceBuffer<unsigned int> reduction_bits;
    BoneGuidedBuffers body_guided;
    BoneGuidedBuffers clothes_guided;
    Collider body;
    Collider clothes;
    Diagnostics diagnostics;

    Impl(
        const float* points, int points_count, const std::int32_t* offsets, int curves,
        const float* body_vertices, int body_vertex_count,
        const std::int32_t* body_triangles, int body_triangle_count,
        const float* body_bones, int body_bone_count,
        const float* clothes_vertices, int clothes_vertex_count,
        const std::int32_t* clothes_triangles, int clothes_triangle_count,
        const float* clothes_bones, int clothes_bone_count,
        const Parameters& p)
        : parameters(p), point_count(points_count), curve_count(curves),
          rod_count(points_count - curves), pin_stride(p.pinned_rods + 1),
          body(body_vertices, body_vertex_count, body_triangles, body_triangle_count,
               body_bones, body_bone_count, 1, p.collision_backend),
          clothes(clothes_vertices, clothes_vertex_count, clothes_triangles, clothes_triangle_count,
                  clothes_bones, clothes_bone_count, 2, p.collision_backend) {
        if (point_count <= 0 || curve_count <= 0 || rod_count <= 0) {
            throw std::invalid_argument("Hair topology is empty");
        }
        if (offsets[0] != 0 || offsets[curve_count] != point_count) {
            throw std::invalid_argument("Invalid curve offsets");
        }
        if (parameters.pinned_rods >= kMaxCurvePoints) {
            throw std::invalid_argument("Pinned rods must stay below the strand point capacity");
        }

        point_offsets.resize(static_cast<std::size_t>(curve_count) + 1);
        for (int curve = 0; curve <= curve_count; ++curve) point_offsets[curve] = offsets[curve];

        std::vector<Particle> host_particles(static_cast<std::size_t>(point_count));
        std::vector<SegmentConstraint> host_segments(static_cast<std::size_t>(rod_count));
        std::vector<float> particle_masses(static_cast<std::size_t>(point_count), 0.0f);
        std::vector<BendConstraint> host_bends;
        host_bends.reserve(static_cast<std::size_t>(std::max(0, rod_count - curve_count)));

        int next_segment = 0;
        for (int curve = 0; curve < curve_count; ++curve) {
            const int begin = point_offsets[curve];
            const int count = point_offsets[curve + 1] - begin;
            if (count < 2 || count > kMaxCurvePoints) {
                throw std::invalid_argument("Each strand must contain 2..64 points");
            }
            for (int local = 0; local < count; ++local) {
                Particle particle{};
                particle.position = host_vec(points, begin + local);
                particle.previous_position = particle.position;
                particle.inertial_target = particle.position;
                particle.curve = curve;
                particle.local_index = local;
                particle.active = local == 0 ? 1 : 0;
                host_particles[static_cast<std::size_t>(begin + local)] = particle;
            }

            bool inactive_tail = false;
            int active_segments = 0;
            for (int local = 0; local < count - 1; ++local, ++next_segment) {
                const int a = begin + local;
                const int b = a + 1;
                // Classify every source edge from the immutable input.  Inactive
                // tail points are collapsed below; measuring the following edge
                // from that already-collapsed particle would accumulate several
                // individually short edges and falsely report an inactive edge
                // in the middle of the strand.
                const float rest_length = length(host_vec(points, b) - host_vec(points, a));
                const bool short_segment =
                    !(rest_length >= parameters.inactive_rod_threshold) || rest_length <= kEpsilon;
                if (inactive_tail && !short_segment) {
                    throw std::invalid_argument("Inactive rod appears in the middle of a strand");
                }
                inactive_tail = inactive_tail || short_segment;
                SegmentConstraint segment{};
                segment.a = a;
                segment.b = b;
                segment.rest_length = inactive_tail ? 0.0f : rest_length;
                segment.curve = curve;
                segment.local_index = local;
                segment.active = inactive_tail ? 0 : 1;
                host_segments[static_cast<std::size_t>(next_segment)] = segment;
                if (segment.active) {
                    ++active_rods;
                    ++active_segments;
                    host_particles[static_cast<std::size_t>(a)].active = 1;
                    host_particles[static_cast<std::size_t>(b)].active = 1;
                    const float segment_mass = parameters.linear_density * rest_length;
                    particle_masses[static_cast<std::size_t>(a)] += 0.5f * segment_mass;
                    particle_masses[static_cast<std::size_t>(b)] += 0.5f * segment_mass;
                } else {
                    host_particles[static_cast<std::size_t>(b)].position =
                        host_particles[static_cast<std::size_t>(a)].position;
                    host_particles[static_cast<std::size_t>(b)].previous_position =
                        host_particles[static_cast<std::size_t>(a)].position;
                    host_particles[static_cast<std::size_t>(b)].inertial_target =
                        host_particles[static_cast<std::size_t>(a)].position;
                }
            }

            for (int local = 0; local + 2 <= active_segments; ++local) {
                const int a = begin + local;
                const int b = a + 2;
                BendConstraint bend{};
                bend.a = a;
                bend.b = b;
                bend.rest_distance = length(
                    host_particles[static_cast<std::size_t>(b)].position -
                    host_particles[static_cast<std::size_t>(a)].position);
                bend.color = (local + 1) % 3;
                bend.active = bend.rest_distance > kEpsilon ? 1 : 0;
                host_bends.push_back(bend);
            }
        }
        if (next_segment != rod_count) throw std::logic_error("Particle topology conversion failed");
        bend_count = static_cast<int>(host_bends.size());

        for (int point = 0; point < point_count; ++point) {
            Particle& particle = host_particles[static_cast<std::size_t>(point)];
            const float mass = particle_masses[static_cast<std::size_t>(point)];
            particle.inverse_mass = particle.active && mass > 0.0f ? 1.0f / mass : 0.0f;
            if (parameters.pinned_rods > 0 && particle.local_index <= parameters.pinned_rods) {
                particle.inverse_mass = 0.0f;
            }
        }

        sample_offsets.resize(static_cast<std::size_t>(rod_count) + 1);
        for (int segment_index = 0; segment_index < rod_count; ++segment_index) {
            sample_offsets[static_cast<std::size_t>(segment_index)] = static_cast<int>(sample_count);
            const SegmentConstraint& segment = host_segments[static_cast<std::size_t>(segment_index)];
            if (!segment.active) continue;
            const double intervals_value = std::ceil(
                static_cast<double>(segment.rest_length) / parameters.bone_sample_spacing);
            if (intervals_value > static_cast<double>(std::numeric_limits<int>::max() - 1)) {
                throw std::length_error("One segment requires too many Bone-Guided samples");
            }
            const int intervals = std::max(1, static_cast<int>(intervals_value));
            sample_count += static_cast<std::size_t>(intervals) + 1;
            if (sample_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                throw std::length_error("Bone-Guided query count exceeds the supported range");
            }
        }
        sample_offsets[static_cast<std::size_t>(rod_count)] = static_cast<int>(sample_count);

        particles.allocate(point_count);
        particles.upload(host_particles.data(), host_particles.size());
        segments.allocate(rod_count);
        segments.upload(host_segments.data(), host_segments.size());
        bends.allocate(host_bends.size());
        bends.upload(host_bends.data(), host_bends.size());
        d_point_offsets.allocate(point_offsets.size());
        d_point_offsets.upload(point_offsets.data(), point_offsets.size());
        d_sample_offsets.allocate(sample_offsets.size());
        d_sample_offsets.upload(sample_offsets.data(), sample_offsets.size());

        const std::size_t pin_values = static_cast<std::size_t>(curve_count) * pin_stride;
        roots_start.allocate(pin_values);
        roots_end.allocate(pin_values);
        output_points.allocate(point_count);
        sync_points.allocate(point_count);
        frame_start_positions.allocate(point_count);
        global_rhs.allocate(point_count);
        global_weight.allocate(point_count);
        seen_body_contacts.allocate(rod_count);
        seen_clothes_contacts.allocate(rod_count);
        device_diagnostics.allocate(1);
        reduction_bits.allocate(1);
        if (parameters.collision_backend == CollisionBackend::BoneGuidedOptix) {
            if (!body.empty()) body_guided.allocate(sample_count);
            if (!clothes.empty()) clothes_guided.allocate(sample_count);
        }
        diagnostics.active_rod_count = active_rods;
        diagnostics.inactive_rod_count = rod_count - active_rods;
    }

    BoneGuidedBuffers& guided_buffers(Collider& collider) {
        return collider.role() == 1 ? body_guided : clothes_guided;
    }

    bgrp::ProjectionOptions guided_options(bool reselect) const {
        bgrp::ProjectionOptions options{};
        options.clearance = parameters.rod_radius + parameters.contact_margin;
        options.ray_epsilon = kBoneRayEpsilon;
        options.max_projection_distance = 0.0f;
        options.bone_hysteresis = parameters.bone_hysteresis;
        options.endpoint_inset = kBoneEndpointInset;
        options.reselect_bones = reselect ? 1u : 0u;
        return options;
    }

    void reset_diagnostics(int substeps, float collider_motion, float hair_motion, bool clamped) {
        diagnostics = {};
        diagnostics.substep_count = substeps;
        diagnostics.active_rod_count = active_rods;
        diagnostics.inactive_rod_count = rod_count - active_rods;
        diagnostics.max_collider_vertex_motion = collider_motion;
        diagnostics.max_hair_center_motion = hair_motion;
        diagnostics.substep_clamped = clamped;
        device_diagnostics.zero();
        seen_body_contacts.zero();
        seen_clothes_contacts.zero();
    }

    void project_guided(Collider& collider, bgrp::Result* results, bool reselect) {
        if (collider.empty() || sample_count == 0) return;
        BoneGuidedBuffers& buffers = guided_buffers(collider);
        const int block = 128;
        const int segment_grid = (rod_count + block - 1) / block;
        prepare_guided_queries_kernel<<<segment_grid, block>>>(
            particles.data(), segments.data(), rod_count, d_sample_offsets.data(),
            buffers.previous_bones.data(), buffers.queries.data(), device_diagnostics.data());
        launch_check("prepare predictive BGRP queries");
        collider.project(buffers.queries.data(), results, sample_count, guided_options(reselect));
        const int sample_grid = (static_cast<int>(sample_count) + block - 1) / block;
        remember_guided_bones_kernel<<<sample_grid, block>>>(
            results, buffers.previous_bones.data(), static_cast<int>(sample_count));
        launch_check("remember predictive BGRP guides");
    }

    void capture_start_contacts() {
        if (parameters.collision_backend != CollisionBackend::BoneGuidedOptix) return;
        if (!body.empty()) project_guided(body, body_guided.start_results.data(), true);
        if (!clothes.empty()) project_guided(clothes, clothes_guided.start_results.data(), true);
    }

    void capture_end_contacts(bool reselect) {
        if (parameters.collision_backend != CollisionBackend::BoneGuidedOptix) return;
        if (!body.empty()) project_guided(body, body_guided.end_results.data(), reselect);
        if (!clothes.empty()) project_guided(clothes, clothes_guided.end_results.data(), reselect);
    }

    void launch_guided_contacts(
        Collider& collider, const bgrp::Result* results, float frame_dt, bool predictive) {
        if (collider.empty() || sample_count == 0) return;
        const int block = 128;
        const int grid = (rod_count + block - 1) / block;
        for (int color = 0; color < 2; ++color) {
            solve_guided_contacts_kernel<<<grid, block>>>(
                particles.data(), segments.data(), rod_count, d_sample_offsets.data(), results,
                collider.view(frame_dt), parameters.rod_radius + parameters.contact_margin,
                parameters.prediction_distance, predictive ? 1 : 0, color,
                seen_body_contacts.data(), seen_clothes_contacts.data(), device_diagnostics.data());
            launch_check("solve predictive BGRP contact constraint");
        }
    }

    void launch_legacy_contacts(Collider& collider, float frame_dt) {
        if (collider.empty()) return;
        const int block = 128;
        const int grid = (rod_count + block - 1) / block;
        for (int color = 0; color < 2; ++color) {
            solve_legacy_contacts_kernel<<<grid, block>>>(
                particles.data(), segments.data(), rod_count, collider.view(frame_dt),
                parameters.rod_radius + parameters.contact_margin, color,
                seen_body_contacts.data(), seen_clothes_contacts.data(), device_diagnostics.data());
            launch_check("solve particle legacy contact constraint");
        }
    }

    // AL penalty ρ is independent of material stiffness k. Coupling ρ ≈ k
    // would make soft local steps stay halfway between |p| and L forever.
    float admm_rho() const {
        return 5.0e3f;
    }

    float admm_bend_rho() const {
        return 5.0e2f;
    }

    void admm_elasticity_iteration() {
        const int block = 128;
        const int segment_grid = (rod_count + block - 1) / block;
        const int bend_grid = bend_count > 0 ? (bend_count + block - 1) / block : 0;
        const int point_grid = (point_count + block - 1) / block;
        const float rho = admm_rho();
        const float bend_rho = admm_bend_rho();

        // 1) Local: project auxiliary edge targets z
        admm_local_stretch_kernel<<<segment_grid, block>>>(
            particles.data(), segments.data(), rod_count, parameters.joint_stiffness, rho);
        launch_check("ADMM local stretch");
        if (bend_count > 0) {
            admm_local_bend_kernel<<<bend_grid, block>>>(
                particles.data(), bends.data(), bend_count, parameters.bend_stiffness, bend_rho);
            launch_check("ADMM local bend");
        }

        // 2) Global: mass-weighted consensus (two Jacobi sweeps)
        for (int sweep = 0; sweep < 2; ++sweep) {
            clear_global_accumulators_kernel<<<point_grid, block>>>(
                global_rhs.data(), global_weight.data(), point_count);
            launch_check("ADMM clear global accumulators");
            admm_accumulate_stretch_kernel<<<segment_grid, block>>>(
                particles.data(), segments.data(), rod_count,
                global_rhs.data(), global_weight.data(), rho);
            launch_check("ADMM accumulate stretch");
            if (bend_count > 0) {
                admm_accumulate_bend_kernel<<<bend_grid, block>>>(
                    particles.data(), bends.data(), bend_count,
                    global_rhs.data(), global_weight.data(), bend_rho);
                launch_check("ADMM accumulate bend");
            }
            admm_apply_global_kernel<<<point_grid, block>>>(
                particles.data(), global_rhs.data(), global_weight.data(), point_count);
            launch_check("ADMM apply global");
        }

        // 3) Dual ascent: u ← u + α ((x_b − x_a) − z)
        admm_dual_stretch_kernel<<<segment_grid, block>>>(
            particles.data(), segments.data(), rod_count);
        launch_check("ADMM dual stretch");
        if (bend_count > 0) {
            admm_dual_bend_kernel<<<bend_grid, block>>>(
                particles.data(), bends.data(), bend_count);
            launch_check("ADMM dual bend");
        }

        // 4) Feasible local projections (colored) — inextensible stretch residual
        //    cleanup and soft bend, matching the paper's local elasticity role.
        if (parameters.joint_stiffness >= 1.0e5f) {
            for (int color = 0; color < 2; ++color) {
                admm_hard_stretch_kernel<<<segment_grid, block>>>(
                    particles.data(), segments.data(), rod_count, color);
                launch_check("ADMM hard stretch feasibility");
            }
        }
        if (bend_count > 0) {
            for (int color = 0; color < 3; ++color) {
                admm_soft_bend_kernel<<<bend_grid, block>>>(
                    particles.data(), bends.data(), bend_count, color,
                    parameters.bend_stiffness, bend_rho);
                launch_check("ADMM soft bend feasibility");
            }
        }
    }

    void solve_iteration(
        float /*dt*/, float root_t, float frame_dt,
        bool predictive, bool direct, bool drive_pin_targets) {
        const int block = 128;
        const int curve_grid = (curve_count + block - 1) / block;
        if (drive_pin_targets) {
            enforce_pin_targets_kernel<<<curve_grid, block>>>(
                particles.data(), d_point_offsets.data(), roots_start.data(), roots_end.data(),
                curve_count, pin_stride, parameters.pinned_rods, root_t);
            launch_check("enforce ADMM pin targets");
        }

        admm_elasticity_iteration();

        // Contact as feasible local projections (paper-style contact local step).
        if (parameters.collision_backend == CollisionBackend::BoneGuidedOptix) {
            if (predictive) {
                if (!body.empty()) launch_guided_contacts(
                    body, body_guided.start_results.data(), frame_dt, true);
                if (!clothes.empty()) launch_guided_contacts(
                    clothes, clothes_guided.start_results.data(), frame_dt, true);
            }
            if (direct) {
                if (!body.empty()) launch_guided_contacts(
                    body, body_guided.end_results.data(), frame_dt, false);
                if (!clothes.empty()) launch_guided_contacts(
                    clothes, clothes_guided.end_results.data(), frame_dt, false);
            }
        } else {
            launch_legacy_contacts(body, frame_dt);
            launch_legacy_contacts(clothes, frame_dt);
        }
    }

    void reset_constraint_duals() {
        const int count = std::max(rod_count, bend_count);
        const int block = 128;
        const int grid = (count + block - 1) / block;
        reset_constraint_duals_kernel<<<grid, block>>>(
            segments.data(), rod_count, bends.data(), bend_count);
        launch_check("reset ADMM dual variables");
    }

    void solve_constraints(float dt, float root_t, float frame_dt) {
        reset_constraint_duals();
        for (int iteration = 0; iteration < parameters.main_iterations; ++iteration) {
            solve_iteration(dt, root_t, frame_dt, true, false, true);
        }
        const bool has_colliders = !body.empty() || !clothes.empty();
        if (!has_colliders) return;
        // Duals are warm-started from main ADMM iterations. Do not zero them
        // for contact repair — only re-query surfaces and continue local/global.
        const int repair_passes = std::max(2, parameters.contact_priority_passes);
        if (parameters.collision_backend == CollisionBackend::BoneGuidedOptix) {
            for (int round = 0; round < 2; ++round) {
                capture_end_contacts(round == 0);
                for (int pass = 0; pass < repair_passes; ++pass) {
                    solve_iteration(dt, root_t, frame_dt, true, true, false);
                }
            }
        } else {
            for (int pass = 0; pass < repair_passes; ++pass) {
                solve_iteration(dt, root_t, frame_dt, false, false, false);
            }
        }
    }

    void reconstruct_and_filter_velocities(float dt, float frame_dt) {
        const int block = 128;
        const int point_grid = (point_count + block - 1) / block;
        reconstruct_velocities_kernel<<<point_grid, block>>>(
            particles.data(), point_count, dt, parameters.max_linear_velocity);
        launch_check("reconstruct ADMM particle velocities");
        if (parameters.collision_backend != CollisionBackend::BoneGuidedOptix ||
            (body.empty() && clothes.empty())) return;
        capture_end_contacts(false);
        const int segment_grid = (rod_count + block - 1) / block;
        for (int color = 0; color < 2; ++color) {
            if (!body.empty()) {
                filter_guided_contact_velocities_kernel<<<segment_grid, block>>>(
                    particles.data(), segments.data(), rod_count, d_sample_offsets.data(),
                    body_guided.end_results.data(), body.view(frame_dt),
                    parameters.rod_radius + parameters.contact_margin,
                    parameters.friction, parameters.restitution, color);
                launch_check("filter Body contact velocity");
            }
            if (!clothes.empty()) {
                filter_guided_contact_velocities_kernel<<<segment_grid, block>>>(
                    particles.data(), segments.data(), rod_count, d_sample_offsets.data(),
                    clothes_guided.end_results.data(), clothes.view(frame_dt),
                    parameters.rod_radius + parameters.contact_margin,
                    parameters.friction, parameters.restitution, color);
                launch_check("filter Clothes contact velocity");
            }
        }
    }

    float reduce_maximum_speed() {
        reduction_bits.zero();
        const int block = 256;
        const int grid = (point_count + block - 1) / block;
        maximum_speed_kernel<<<grid, block>>>(
            particles.data(), point_count, reduction_bits.data());
        launch_check("reduce particle speed");
        unsigned int bits = 0;
        reduction_bits.download(&bits, 1);
        return std::bit_cast<float>(bits);
    }

    float reduce_pin_motion() {
        reduction_bits.zero();
        const int count = curve_count * pin_stride;
        const int block = 256;
        const int grid = (count + block - 1) / block;
        maximum_vector_delta_kernel<<<grid, block>>>(
            roots_start.data(), roots_end.data(), count, reduction_bits.data());
        launch_check("reduce pin target motion");
        unsigned int bits = 0;
        reduction_bits.download(&bits, 1);
        return std::bit_cast<float>(bits);
    }

    void store_frame_start() {
        const int block = 256;
        const int grid = (point_count + block - 1) / block;
        copy_positions_kernel<<<grid, block>>>(
            particles.data(), frame_start_positions.data(), point_count);
        launch_check("store ADMM frame-start positions");
    }

    float reduce_frame_motion() {
        reduction_bits.zero();
        const int block = 256;
        const int grid = (point_count + block - 1) / block;
        maximum_particle_delta_kernel<<<grid, block>>>(
            particles.data(), frame_start_positions.data(), point_count, reduction_bits.data());
        launch_check("reduce ADMM frame motion");
        unsigned int bits = 0;
        reduction_bits.download(&bits, 1);
        return std::bit_cast<float>(bits);
    }

    Result finish_result(float frame_dt) {
        const int block = 128;
        const int curve_grid = (curve_count + block - 1) / block;
        const int point_grid = (point_count + block - 1) / block;
        const int constraint_grid = (std::max(rod_count, bend_count) + block - 1) / block;
        collapse_inactive_tails_kernel<<<curve_grid, block>>>(
            particles.data(), d_point_offsets.data(), curve_count);
        launch_check("collapse inactive ADMM tails");
        reset_final_metrics_kernel<<<1, 1>>>(device_diagnostics.data());
        launch_check("reset ADMM final metrics");
        audit_constraints_kernel<<<constraint_grid, block>>>(
            particles.data(), segments.data(), rod_count, bends.data(), bend_count,
            device_diagnostics.data());
        launch_check("audit ADMM constraints");

        if (parameters.collision_backend == CollisionBackend::BoneGuidedOptix) {
            capture_end_contacts(true);
            const int segment_grid = (rod_count + block - 1) / block;
            if (!body.empty()) {
                audit_guided_contacts_kernel<<<segment_grid, block>>>(
                    particles.data(), segments.data(), rod_count, d_sample_offsets.data(),
                    body_guided.end_results.data(), parameters.rod_radius + parameters.contact_margin,
                    device_diagnostics.data());
                launch_check("audit final Body BGRP contacts");
            }
            if (!clothes.empty()) {
                audit_guided_contacts_kernel<<<segment_grid, block>>>(
                    particles.data(), segments.data(), rod_count, d_sample_offsets.data(),
                    clothes_guided.end_results.data(), parameters.rod_radius + parameters.contact_margin,
                    device_diagnostics.data());
                launch_check("audit final Clothes BGRP contacts");
            }
        } else {
            const int segment_grid = (rod_count + block - 1) / block;
            if (!body.empty()) {
                audit_legacy_contacts_kernel<<<segment_grid, block>>>(
                    particles.data(), segments.data(), rod_count, body.view(frame_dt),
                    parameters.rod_radius + parameters.contact_margin, device_diagnostics.data());
                launch_check("audit final Body legacy contacts");
            }
            if (!clothes.empty()) {
                audit_legacy_contacts_kernel<<<segment_grid, block>>>(
                    particles.data(), segments.data(), rod_count, clothes.view(frame_dt),
                    parameters.rod_radius + parameters.contact_margin, device_diagnostics.data());
                launch_check("audit final Clothes legacy contacts");
            }
        }

        finite_particles_kernel<<<point_grid, block>>>(
            particles.data(), point_count, device_diagnostics.data());
        launch_check("validate finite ADMM particles");
        copy_positions_kernel<<<point_grid, block>>>(
            particles.data(), output_points.data(), point_count);
        launch_check("copy ADMM output points");
        cuda_check(cudaDeviceSynchronize(), "synchronize ADMM result");

        DeviceDiagnostics device{};
        device_diagnostics.download(&device, 1);
        diagnostics.body_contact_count = device.body_contacts;
        diagnostics.clothes_contact_count = device.clothes_contacts;
        diagnostics.max_penetration = std::bit_cast<float>(device.max_penetration_bits);
        diagnostics.max_joint_gap = std::bit_cast<float>(device.max_joint_gap_bits);
        diagnostics.max_bend_error = std::bit_cast<float>(device.max_bend_error_bits);
        diagnostics.max_tangent_error = std::bit_cast<float>(device.max_tangent_error_bits);
        diagnostics.max_output_center_error = 0.0f;
        diagnostics.nan_inf_count = device.nan_inf;
        diagnostics.bvh_traversal_overflow_count = 0;
        diagnostics.bone_guided_query_count = device.bone_guided_queries;
        if (device.nan_inf != 0) throw std::runtime_error("ADMM CUDA core produced NaN or Inf");

        std::vector<Vec3> host_points(static_cast<std::size_t>(point_count));
        output_points.download(host_points.data(), host_points.size());
        Result result;
        result.points.resize(static_cast<std::size_t>(point_count) * 3);
        std::memcpy(result.points.data(), host_points.data(), result.points.size() * sizeof(float));
        result.diagnostics = diagnostics;
        return result;
    }
};

Simulator::Simulator(
    const float* points, int point_count,
    const std::int32_t* curve_offsets, int curve_count,
    const float* body_vertices, int body_vertex_count,
    const std::int32_t* body_triangles, int body_triangle_count,
    const float* body_bones, int body_bone_count,
    const float* clothes_vertices, int clothes_vertex_count,
    const std::int32_t* clothes_triangles, int clothes_triangle_count,
    const float* clothes_bones, int clothes_bone_count,
    const Parameters& parameters) {
    validate_parameters(parameters);
    if (curve_count <= 0 || curve_offsets == nullptr) {
        throw std::invalid_argument("Curve offsets pointer/count is invalid");
    }
    require_finite_vectors(points, point_count, "Hair points");
    impl_ = std::make_unique<Impl>(
        points, point_count, curve_offsets, curve_count,
        body_vertices, body_vertex_count, body_triangles, body_triangle_count,
        body_bones, body_bone_count,
        clothes_vertices, clothes_vertex_count, clothes_triangles, clothes_triangle_count,
        clothes_bones, clothes_bone_count, parameters);
}

Simulator::~Simulator() = default;

Result Simulator::project_initial(const float* pins, int pin_count) {
    const int expected = impl_->curve_count * impl_->pin_stride;
    if (pin_count != expected) {
        throw std::invalid_argument("Pin target count does not match curves x (pinned_rods + 1)");
    }
    require_finite_vectors(pins, pin_count, "Pin targets");
    std::vector<Vec3> pin_values(static_cast<std::size_t>(pin_count));
    for (int i = 0; i < pin_count; ++i) pin_values[static_cast<std::size_t>(i)] = host_vec(pins, i);
    impl_->roots_start.upload(pin_values.data(), pin_values.size());
    impl_->roots_end.upload(pin_values.data(), pin_values.size());
    impl_->body.sample(0.0f);
    impl_->clothes.sample(0.0f);
    impl_->reset_diagnostics(0, 0.0f, 0.0f, false);
    impl_->capture_start_contacts();
    const float dt = 1.0f / std::max(impl_->parameters.fps, 1.0f);
    impl_->solve_constraints(dt, 1.0f, dt);
    const int block = 128;
    const int point_grid = (impl_->point_count + block - 1) / block;
    zero_particle_velocities_kernel<<<point_grid, block>>>(
        impl_->particles.data(), impl_->point_count);
    launch_check("zero initial ADMM velocities");
    impl_->store_frame_start();
    impl_->last_hair_motion = 0.0f;
    return impl_->finish_result(dt);
}

Result Simulator::advance(
    float frame_dt, const float* pins, int pin_count,
    const float* body_vertices, int body_vertex_count,
    const float* body_bones, int body_bone_count,
    const float* clothes_vertices, int clothes_vertex_count,
    const float* clothes_bones, int clothes_bone_count) {
    if (!(frame_dt > 0.0f) || !std::isfinite(frame_dt)) {
        throw std::invalid_argument("Frame dt must be finite and positive");
    }
    const int expected = impl_->curve_count * impl_->pin_stride;
    if (pin_count != expected) {
        throw std::invalid_argument("Pin target count does not match curves x (pinned_rods + 1)");
    }
    require_finite_vectors(pins, pin_count, "Pin targets");
    std::vector<Vec3> pin_values(static_cast<std::size_t>(pin_count));
    for (int i = 0; i < pin_count; ++i) pin_values[static_cast<std::size_t>(i)] = host_vec(pins, i);
    impl_->roots_end.upload(pin_values.data(), pin_values.size());

    const float body_motion = impl_->body.upload_end_and_measure(
        body_vertices, body_vertex_count, body_bones, body_bone_count);
    const float clothes_motion = impl_->clothes.upload_end_and_measure(
        clothes_vertices, clothes_vertex_count, clothes_bones, clothes_bone_count);
    const float collider_motion = std::max(body_motion, clothes_motion);
    const float maximum_speed = impl_->reduce_maximum_speed();
    const float pin_motion = impl_->reduce_pin_motion();
    const Vec3 gravity{
        impl_->parameters.gravity[0], impl_->parameters.gravity[1], impl_->parameters.gravity[2]};
    const float velocity_prediction =
        maximum_speed * frame_dt + 0.5f * length(gravity) * frame_dt * frame_dt;
    const float hair_motion_estimate = std::max({
        impl_->last_hair_motion, pin_motion, velocity_prediction});
    const float relative_motion = hair_motion_estimate + collider_motion;
    int requested = impl_->parameters.minimum_substeps;
    if (impl_->parameters.adaptive_substeps) {
        const float conservative_budget = std::min(
            impl_->parameters.max_motion_per_substep,
            0.5f * impl_->parameters.prediction_distance);
        requested = std::max(
            requested,
            static_cast<int>(std::ceil(relative_motion / conservative_budget)));
    }
    const bool clamped = requested > impl_->parameters.maximum_substeps;
    const int substeps = std::clamp(
        requested, impl_->parameters.minimum_substeps, impl_->parameters.maximum_substeps);
    impl_->reset_diagnostics(substeps, collider_motion, hair_motion_estimate, clamped);
    impl_->store_frame_start();

    const float dt = frame_dt / static_cast<float>(substeps);
    const int block = 128;
    const int point_grid = (impl_->point_count + block - 1) / block;
    impl_->body.sample(0.0f);
    impl_->clothes.sample(0.0f);
    for (int step = 0; step < substeps; ++step) {
        impl_->capture_start_contacts();
        const float frame_t = static_cast<float>(step + 1) / static_cast<float>(substeps);
        impl_->body.sample(frame_t);
        impl_->clothes.sample(frame_t);
        integrate_particles_kernel<<<point_grid, block>>>(
            impl_->particles.data(), impl_->point_count, dt, gravity,
            impl_->parameters.global_damping, impl_->parameters.max_linear_velocity);
        launch_check("integrate ADMM particles");
        impl_->solve_constraints(dt, frame_t, frame_dt);
        impl_->reconstruct_and_filter_velocities(dt, frame_dt);
    }

    const float measured_motion = impl_->reduce_frame_motion();
    impl_->last_hair_motion = measured_motion;
    impl_->diagnostics.max_hair_center_motion = measured_motion;
    impl_->body.commit();
    impl_->clothes.commit();
    impl_->roots_start.swap(impl_->roots_end);
    return impl_->finish_result(frame_dt);
}

void Simulator::sync_display(const float* points, int point_count) {
    if (point_count != impl_->point_count) throw std::invalid_argument("Display point count changed");
    require_finite_vectors(points, point_count, "Display points");
    std::vector<Vec3> values(static_cast<std::size_t>(point_count));
    for (int i = 0; i < point_count; ++i) values[static_cast<std::size_t>(i)] = host_vec(points, i);
    impl_->sync_points.upload(values.data(), values.size());
    const int block = 128;
    const int grid = (point_count + block - 1) / block;
    sync_display_particles_kernel<<<grid, block>>>(
        impl_->particles.data(), impl_->sync_points.data(), point_count,
        impl_->parameters.pinned_rods);
    launch_check("sync evaluated ADMM display");
    cuda_check(cudaDeviceSynchronize(), "synchronize ADMM display state");
}

Result Simulator::reconcile_display(const float* pins, int pin_count) {
    const int expected = impl_->curve_count * impl_->pin_stride;
    if (pin_count != expected) {
        throw std::invalid_argument("Pin target count does not match curves x (pinned_rods + 1)");
    }
    require_finite_vectors(pins, pin_count, "Pin targets");
    std::vector<Vec3> pin_values(static_cast<std::size_t>(pin_count));
    for (int i = 0; i < pin_count; ++i) pin_values[static_cast<std::size_t>(i)] = host_vec(pins, i);
    impl_->roots_start.upload(pin_values.data(), pin_values.size());
    impl_->roots_end.upload(pin_values.data(), pin_values.size());
    const int block = 128;
    const int point_grid = (impl_->point_count + block - 1) / block;
    set_previous_positions_kernel<<<point_grid, block>>>(
        impl_->particles.data(), impl_->point_count);
    launch_check("store reconciled ADMM positions");
    impl_->capture_start_contacts();
    const float dt = 1.0f / std::max(impl_->parameters.fps, 1.0f);
    impl_->solve_constraints(dt, 1.0f, dt);
    return impl_->finish_result(dt);
}

int Simulator::point_count() const { return impl_->point_count; }
int Simulator::curve_count() const { return impl_->curve_count; }
int Simulator::rod_count() const { return impl_->rod_count; }
int Simulator::pin_stride() const { return impl_->pin_stride; }

DeviceInfo query_device_info() {
    DeviceInfo info;
    int count = 0;
    cudaError_t error = cudaGetDeviceCount(&count);
    if (error != cudaSuccess) {
        info.error = cudaGetErrorString(error);
        cudaGetLastError();
        return info;
    }
    if (count <= 0) { info.error = "No NVIDIA CUDA device found"; return info; }
    cudaDeviceProp properties{};
    error = cudaGetDeviceProperties(&properties, 0);
    if (error != cudaSuccess) { info.error = cudaGetErrorString(error); return info; }
    info.cuda_available = true;
    info.name = properties.name;
    info.compute_major = properties.major;
    info.compute_minor = properties.minor;
    info.total_memory = properties.totalGlobalMem;
    return info;
}

}  // namespace admm
