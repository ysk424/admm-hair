#include "bgrp/bone_guided_ray_projection.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using bgrp::BoneSegment;
using bgrp::ProjectionOptions;
using bgrp::Query;
using bgrp::Result;
using bgrp::Triangle;
using bgrp::Vec3;
using bgrp::Visibility;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(float actual, float expected, float tolerance, const std::string& name) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(
            name + " expected " + std::to_string(expected) + ", got " +
            std::to_string(actual));
    }
}

void cuda_require(cudaError_t result, const std::string& operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(operation + ": " + cudaGetErrorString(result));
    }
}

std::vector<Vec3> cube(float half_extent) {
    return {
        {-half_extent, -half_extent, -half_extent},
        { half_extent, -half_extent, -half_extent},
        { half_extent,  half_extent, -half_extent},
        {-half_extent,  half_extent, -half_extent},
        {-half_extent, -half_extent,  half_extent},
        { half_extent, -half_extent,  half_extent},
        { half_extent,  half_extent,  half_extent},
        {-half_extent,  half_extent,  half_extent},
    };
}

constexpr std::array<Triangle, 12> cube_triangles{{
    {0, 2, 1}, {0, 3, 2},
    {4, 5, 6}, {4, 6, 7},
    {0, 1, 5}, {0, 5, 4},
    {3, 7, 6}, {3, 6, 2},
    {0, 4, 7}, {0, 7, 3},
    {1, 2, 6}, {1, 6, 5},
}};

}  // namespace

int main(int argc, char** argv) {
    try {
        bgrp::Projector projector;
        const std::vector<Vec3> initial_cube = cube(1.0f);
        projector.set_mesh(initial_cube, cube_triangles);
        const std::array<BoneSegment, 2> bones{{
            {{0.0f, 0.0f, -0.5f}, {0.0f, 0.0f, 0.5f}, 42u, 1u},
            {{0.0f, 0.015f, -0.5f}, {0.0f, 0.015f, 0.5f}, 99u, 1u},
        }};
        projector.set_bones(bones);

        ProjectionOptions options{};
        options.clearance = 0.01f;
        options.ray_epsilon = 1.0e-5f;
        options.max_projection_distance = 4.0f;

        const std::array<Query, 8> queries{{
            {{ 2.000f, 0.0f, 0.0f}, -1},
            {{ 0.500f, 0.0f, 0.0f}, -1},
            {{ 1.005f, 0.0f, 0.0f}, -1},
            {{-2.000f, 0.0f, 0.0f}, -1},
            {{ 0.000f, 0.0f, 0.0f}, -1},
            {{ 0.001f, 0.010f, 0.0f}, 0},
            {{ 0.001f, 0.030f, 0.0f}, 0},
            {{ 2.000f, 0.0f, 0.0f}, 0, 0},
        }};
        const std::vector<Result> results = projector.project(queries, options);

        require(results[0].visibility == Visibility::BoneOccluded, "outside point must occlude bone");
        require(results[0].has_surface != 0, "outside point must report a surface");
        require(results[0].bone_id == 42u, "stable bone id must round-trip");
        near(results[0].surface_point.x, 1.0f, 1.0e-4f, "outside surface x");
        near(results[0].outward_normal.x, 1.0f, 1.0e-4f, "outside normal x");
        near(results[0].signed_separation, 1.0f, 1.0e-4f, "outside separation");
        near(results[0].correction_distance, 0.0f, 1.0e-5f, "outside correction");

        require(results[1].visibility == Visibility::BoneVisible, "inside point must see bone");
        require(results[1].has_surface != 0, "inside point must find an exit surface");
        near(results[1].surface_point.x, 1.0f, 1.0e-4f, "inside exit x");
        near(results[1].signed_separation, -0.5f, 1.0e-4f, "inside separation");
        near(results[1].correction_distance, 0.51f, 1.0e-4f, "inside correction");
        near(results[1].corrected_point.x, 1.01f, 1.0e-4f, "inside corrected x");

        require(results[2].visibility == Visibility::BoneOccluded, "near outside point must occlude bone");
        near(results[2].signed_separation, 0.005f, 1.0e-4f, "near outside separation");
        near(results[2].correction_distance, 0.005f, 1.0e-4f, "near outside correction");
        near(results[2].corrected_point.x, 1.01f, 1.0e-4f, "near outside corrected x");

        require(results[3].visibility == Visibility::BoneOccluded, "negative outside point must occlude bone");
        near(results[3].surface_point.x, -1.0f, 1.0e-4f, "negative surface x");
        near(results[3].outward_normal.x, -1.0f, 1.0e-4f, "negative normal x");

        require(results[4].visibility == Visibility::Unknown, "point on guide must be explicitly unknown");
        require(results[4].has_surface == 0, "unknown result must not invent a surface");
        require(results[5].bone_index == 0, "one-centimetre hysteresis must retain previous bone");
        require(results[5].bone_id == 42u, "retained bone id must be stable");
        require(results[6].bone_index == 1, "bone must switch when the distance advantage exceeds hysteresis");
        require(results[6].bone_id == 99u, "switched bone id must be stable");
        require(results[7].visibility == Visibility::Unknown, "disabled query must remain unknown");
        require(results[7].has_surface == 0, "disabled query must not trace a surface");

        const std::vector<Vec3> expanded_cube = cube(1.2f);
        projector.update_mesh(expanded_cube);
        const std::array<Query, 1> update_query{{{{1.1f, 0.0f, 0.0f}, 0}}};
        const std::vector<Result> updated = projector.project(update_query, options);
        require(updated[0].visibility == Visibility::BoneVisible, "updated inside point must see bone");
        near(updated[0].surface_point.x, 1.2f, 1.0e-4f, "updated surface x");
        near(updated[0].corrected_point.x, 1.21f, 1.0e-4f, "updated corrected x");

        cudaStream_t stream = nullptr;
        Query* device_query = nullptr;
        Result* device_result = nullptr;
        Vec3* device_vertices = nullptr;
        BoneSegment* device_bones = nullptr;
        cuda_require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create test stream");
        cuda_require(cudaMalloc(reinterpret_cast<void**>(&device_query), sizeof(Query)), "allocate device query");
        cuda_require(cudaMalloc(reinterpret_cast<void**>(&device_result), sizeof(Result)), "allocate device result");
        cuda_require(
            cudaMalloc(reinterpret_cast<void**>(&device_vertices), expanded_cube.size() * sizeof(Vec3)),
            "allocate device vertices");
        cuda_require(
            cudaMalloc(reinterpret_cast<void**>(&device_bones), bones.size() * sizeof(BoneSegment)),
            "allocate device bones");

        const std::vector<Vec3> device_updated_cube = cube(1.4f);
        const Query asynchronous_query{{1.3f, 0.0f, 0.0f}, 0};
        cuda_require(
            cudaMemcpyAsync(
                device_vertices,
                device_updated_cube.data(),
                device_updated_cube.size() * sizeof(Vec3),
                cudaMemcpyHostToDevice,
                stream),
            "upload device vertices");
        cuda_require(
            cudaMemcpyAsync(
                device_bones,
                bones.data(),
                bones.size() * sizeof(BoneSegment),
                cudaMemcpyHostToDevice,
                stream),
            "upload device bones");
        cuda_require(
            cudaMemcpyAsync(
                device_query,
                &asynchronous_query,
                sizeof(Query),
                cudaMemcpyHostToDevice,
                stream),
            "upload device query");
        projector.update_mesh_device(device_vertices, device_updated_cube.size(), stream);
        projector.update_bones_device(device_bones, bones.size(), stream);
        projector.project_device(device_query, device_result, 1, stream, options);
        Result asynchronous_result{};
        cuda_require(
            cudaMemcpyAsync(
                &asynchronous_result,
                device_result,
                sizeof(Result),
                cudaMemcpyDeviceToHost,
                stream),
            "download device result");
        cuda_require(cudaStreamSynchronize(stream), "synchronize device API test");
        require(
            asynchronous_result.visibility == Visibility::BoneVisible,
            "device API updated point must see bone");
        near(asynchronous_result.surface_point.x, 1.4f, 1.0e-4f, "device API surface x");
        near(asynchronous_result.corrected_point.x, 1.41f, 1.0e-4f, "device API corrected x");

        cudaFree(device_bones);
        cudaFree(device_vertices);
        cudaFree(device_result);
        cudaFree(device_query);
        cudaStreamDestroy(stream);

        if (argc > 1 && std::string(argv[1]) == "--benchmark") {
            constexpr std::size_t side = 256;
            constexpr std::size_t query_count = side * side;
            std::vector<Query> benchmark_queries(query_count);
            std::vector<Result> benchmark_results(query_count);
            for (std::size_t y = 0; y < side; ++y) {
                for (std::size_t z = 0; z < side; ++z) {
                    const float fy = -1.0f + 2.0f * static_cast<float>(y) / static_cast<float>(side - 1);
                    const float fz = -1.0f + 2.0f * static_cast<float>(z) / static_cast<float>(side - 1);
                    benchmark_queries[y * side + z] = {{2.0f, fy, fz}, 0};
                }
            }
            ProjectionOptions benchmark_options = options;
            benchmark_options.reselect_bones = 0;
            projector.project(benchmark_queries, benchmark_results, benchmark_options);
            constexpr int repetitions = 50;
            const auto started = std::chrono::steady_clock::now();
            for (int repetition = 0; repetition < repetitions; ++repetition) {
                projector.project(benchmark_queries, benchmark_results, benchmark_options);
            }
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - started).count();
            require(
                benchmark_results.front().visibility == Visibility::BoneOccluded,
                "benchmark result must remain valid");
            std::cout << query_count << " batched host queries: "
                      << elapsed_ms / repetitions << " ms average\n";
        }

        std::cout << "Bone-Guided Ray Projection smoke test passed on "
                  << projector.device_name() << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Bone-Guided Ray Projection smoke test failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
