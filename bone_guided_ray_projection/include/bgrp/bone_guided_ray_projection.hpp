#pragma once

#include "bgrp/types.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace bgrp {

// Reusable OptiX-backed projector. A Projector owns one deforming triangle GAS
// and one guide set. It is movable but deliberately not thread-safe: use one
// instance per CUDA stream when launches may overlap. The caller must finish
// externally streamed work before destroying the Projector or using a
// synchronous host method on the same instance.
class Projector {
public:
    explicit Projector(int cuda_device = 0);
    ~Projector();

    Projector(const Projector&) = delete;
    Projector& operator=(const Projector&) = delete;
    Projector(Projector&&) noexcept;
    Projector& operator=(Projector&&) noexcept;

    // Builds a deformable triangle GAS. Topology remains fixed until this is
    // called again; update_mesh() changes only the vertex positions.
    void set_mesh(std::span<const Vec3> vertices, std::span<const Triangle> triangles);
    void update_mesh(std::span<const Vec3> vertices);

    // Asynchronous device-to-device update followed by an OptiX GAS UPDATE on
    // the supplied stream. The input pointer only needs to remain valid until
    // the stream reaches the copy.
    void update_mesh_device(
        const Vec3* device_vertices, std::size_t vertex_count, cudaStream_t stream);

    void set_bones(std::span<const BoneSegment> bones);
    void update_bones(std::span<const BoneSegment> bones);
    void update_bones_device(
        const BoneSegment* device_bones, std::size_t bone_count, cudaStream_t stream);

    [[nodiscard]] std::vector<Result> project(
        std::span<const Query> queries, const ProjectionOptions& options = {});
    void project(
        std::span<const Query> queries,
        std::span<Result> results,
        const ProjectionOptions& options = {});

    // Fully asynchronous device API. Queries and results must be CUDA device
    // pointers. Mesh/bone updates and this launch must use an ordered stream.
    void project_device(
        const Query* device_queries,
        Result* device_results,
        std::size_t query_count,
        cudaStream_t stream,
        const ProjectionOptions& options = {});

    [[nodiscard]] std::size_t vertex_count() const noexcept;
    [[nodiscard]] std::size_t triangle_count() const noexcept;
    [[nodiscard]] std::size_t bone_count() const noexcept;
    [[nodiscard]] int cuda_device() const noexcept;
    [[nodiscard]] const std::string& device_name() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace bgrp
