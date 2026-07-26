#include "bgrp/bone_guided_ray_projection.hpp"

#include "device_shared.hpp"
#include "embedded_optixir.hpp"

#include <optix.h>
#include <optix_stubs.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace bgrp {
namespace {

void cuda_check(cudaError_t result, const char* operation) {
    if (result == cudaSuccess) {
        return;
    }
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorName(result) + " (" +
        cudaGetErrorString(result) + ")");
}

void optix_check(OptixResult result, const char* operation) {
    if (result == OPTIX_SUCCESS) {
        return;
    }
    std::ostringstream message;
    message << operation << ": OptiX error " << static_cast<int>(result);
    const char* name = optixGetErrorName(result);
    const char* description = optixGetErrorString(result);
    if (name != nullptr) {
        message << " (" << name << ')';
    }
    if (description != nullptr) {
        message << ": " << description;
    }
    throw std::runtime_error(message.str());
}

void optix_check_log(
    OptixResult result,
    const char* operation,
    const char* log,
    std::size_t log_size) {
    if (result == OPTIX_SUCCESS) {
        return;
    }
    std::ostringstream message;
    message << operation << ": OptiX error " << static_cast<int>(result);
    const char* name = optixGetErrorName(result);
    if (name != nullptr) {
        message << " (" << name << ')';
    }
    if (log != nullptr && log_size != 0 && log[0] != '\0') {
        message << "\n" << log;
    }
    throw std::runtime_error(message.str());
}

OptixResult initialize_optix_once() {
    static std::once_flag initialized;
    static OptixResult result = OPTIX_ERROR_INTERNAL_ERROR;
    std::call_once(initialized, [] { result = optixInit(); });
    return result;
}

bool finite(Vec3 value) {
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

void validate_options(const ProjectionOptions& options) {
    const bool valid =
        std::isfinite(options.clearance) && options.clearance >= 0.0f &&
        std::isfinite(options.ray_epsilon) && options.ray_epsilon > 0.0f &&
        std::isfinite(options.max_projection_distance) &&
        options.max_projection_distance >= 0.0f &&
        std::isfinite(options.bone_hysteresis) && options.bone_hysteresis >= 0.0f &&
        std::isfinite(options.endpoint_inset) && options.endpoint_inset >= 0.0f &&
        options.reselect_bones <= 1;
    if (!valid) {
        throw std::invalid_argument("Bone-Guided Ray Projection options are invalid");
    }
}

float mesh_diagonal(std::span<const Vec3> vertices) {
    Vec3 lower = vertices.front();
    Vec3 upper = vertices.front();
    for (const Vec3 vertex : vertices) {
        lower.x = std::min(lower.x, vertex.x);
        lower.y = std::min(lower.y, vertex.y);
        lower.z = std::min(lower.z, vertex.z);
        upper.x = std::max(upper.x, vertex.x);
        upper.y = std::max(upper.y, vertex.y);
        upper.z = std::max(upper.z, vertex.z);
    }
    const float x = upper.x - lower.x;
    const float y = upper.y - lower.y;
    const float z = upper.z - lower.z;
    return std::sqrt(x * x + y * y + z * z);
}

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { reset(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    void resize(std::size_t size) {
        if (size == size_) {
            return;
        }
        reset();
        if (size == 0) {
            return;
        }
        cuda_check(
            cudaMalloc(reinterpret_cast<void**>(&data_), size * sizeof(T)),
            "allocate CUDA device buffer");
        size_ = size;
    }

    void ensure_capacity(std::size_t size) {
        if (size <= size_) {
            return;
        }
        resize(size);
    }

    void reset() noexcept {
        if (data_ != nullptr) {
            cudaFree(data_);
            data_ = nullptr;
            size_ = 0;
        }
    }

    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] CUdeviceptr address() const noexcept {
        return reinterpret_cast<CUdeviceptr>(data_);
    }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) EmptySbtRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE]{};
};

static_assert(sizeof(Vec3) == sizeof(float) * 3);
static_assert(sizeof(Triangle) == sizeof(std::uint32_t) * 3);
static_assert(alignof(EmptySbtRecord) == OPTIX_SBT_RECORD_ALIGNMENT);

}  // namespace

struct Projector::Impl {
    explicit Impl(int requested_device) : device(requested_device) {
        int device_count = 0;
        cuda_check(cudaGetDeviceCount(&device_count), "enumerate CUDA devices");
        if (device < 0 || device >= device_count) {
            throw std::invalid_argument("CUDA device index is out of range");
        }
        activate();

        cudaDeviceProp properties{};
        cuda_check(cudaGetDeviceProperties(&properties, device), "query CUDA device");
        device_name = properties.name;
        cuda_check(cudaFree(nullptr), "initialize CUDA runtime context");
        cuda_check(
            cudaStreamCreateWithFlags(&internal_stream, cudaStreamNonBlocking),
            "create Bone-Guided Ray Projection CUDA stream");

        try {
            optix_check(initialize_optix_once(), "initialize OptiX");
            OptixDeviceContextOptions context_options{};
            context_options.logCallbackLevel = 0;
            optix_check(
                optixDeviceContextCreate(nullptr, &context_options, &context),
                "create OptiX device context");
            create_pipeline();
            launch_params.resize(1);
        } catch (...) {
            destroy();
            throw;
        }
    }

    ~Impl() { destroy(); }

    void activate() const { cuda_check(cudaSetDevice(device), "select CUDA device"); }

    void destroy() noexcept {
        cudaSetDevice(device);
        if (internal_stream != nullptr) {
            cudaStreamSynchronize(internal_stream);
        }
        if (pipeline != nullptr) {
            optixPipelineDestroy(pipeline);
            pipeline = nullptr;
        }
        if (hit_group != nullptr) {
            optixProgramGroupDestroy(hit_group);
            hit_group = nullptr;
        }
        if (miss_group != nullptr) {
            optixProgramGroupDestroy(miss_group);
            miss_group = nullptr;
        }
        if (raygen_group != nullptr) {
            optixProgramGroupDestroy(raygen_group);
            raygen_group = nullptr;
        }
        if (module != nullptr) {
            optixModuleDestroy(module);
            module = nullptr;
        }
        if (context != nullptr) {
            optixDeviceContextDestroy(context);
            context = nullptr;
        }
        if (internal_stream != nullptr) {
            cudaStreamDestroy(internal_stream);
            internal_stream = nullptr;
        }
    }

    void create_pipeline() {
        OptixModuleCompileOptions module_options{};
        module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
        module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

        pipeline_options = {};
        pipeline_options.usesMotionBlur = false;
        pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipeline_options.numPayloadValues = 4;
        pipeline_options.numAttributeValues = 2;
        pipeline_options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
        pipeline_options.pipelineLaunchParamsVariableName = "params";
        pipeline_options.pipelineLaunchParamsSizeInBytes = sizeof(detail::LaunchParams);
        pipeline_options.usesPrimitiveTypeFlags =
            static_cast<unsigned int>(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);

        std::array<char, 8192> log{};
        std::size_t log_size = log.size();
        const OptixResult module_result = optixModuleCreate(
            context,
            &module_options,
            &pipeline_options,
            reinterpret_cast<const char*>(detail::bgrp_device_optixir),
            detail::bgrp_device_optixir_size,
            log.data(),
            &log_size,
            &module);
        optix_check_log(module_result, "create Bone-Guided Ray Projection OptiX module", log.data(), log_size);

        OptixProgramGroupOptions group_options{};
        OptixProgramGroupDesc raygen_desc{};
        raygen_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        raygen_desc.raygen.module = module;
        raygen_desc.raygen.entryFunctionName = "__raygen__bgrp_project";
        log.fill('\0');
        log_size = log.size();
        optix_check_log(
            optixProgramGroupCreate(
                context, &raygen_desc, 1, &group_options, log.data(), &log_size, &raygen_group),
            "create Bone-Guided Ray Projection raygen program",
            log.data(),
            log_size);

        OptixProgramGroupDesc miss_desc{};
        miss_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        miss_desc.miss.module = module;
        miss_desc.miss.entryFunctionName = "__miss__bgrp";
        log.fill('\0');
        log_size = log.size();
        optix_check_log(
            optixProgramGroupCreate(
                context, &miss_desc, 1, &group_options, log.data(), &log_size, &miss_group),
            "create Bone-Guided Ray Projection miss program",
            log.data(),
            log_size);

        OptixProgramGroupDesc hit_desc{};
        hit_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        hit_desc.hitgroup.moduleCH = module;
        hit_desc.hitgroup.entryFunctionNameCH = "__closesthit__bgrp";
        log.fill('\0');
        log_size = log.size();
        optix_check_log(
            optixProgramGroupCreate(
                context, &hit_desc, 1, &group_options, log.data(), &log_size, &hit_group),
            "create Bone-Guided Ray Projection closest-hit program",
            log.data(),
            log_size);

        const std::array<OptixProgramGroup, 3> groups{raygen_group, miss_group, hit_group};
        OptixPipelineLinkOptions link_options{};
        link_options.maxTraceDepth = 1;
        log.fill('\0');
        log_size = log.size();
        optix_check_log(
            optixPipelineCreate(
                context,
                &pipeline_options,
                &link_options,
                groups.data(),
                static_cast<unsigned int>(groups.size()),
                log.data(),
                &log_size,
                &pipeline),
            "link Bone-Guided Ray Projection pipeline",
            log.data(),
            log_size);
        optix_check(
            optixPipelineSetStackSizeFromCallDepths(pipeline, 1, 0, 0, 0, 1),
            "set Bone-Guided Ray Projection stack size");

        EmptySbtRecord raygen_record{};
        EmptySbtRecord miss_record{};
        EmptySbtRecord hit_record{};
        optix_check(optixSbtRecordPackHeader(raygen_group, &raygen_record), "pack raygen SBT record");
        optix_check(optixSbtRecordPackHeader(miss_group, &miss_record), "pack miss SBT record");
        optix_check(optixSbtRecordPackHeader(hit_group, &hit_record), "pack hit SBT record");
        raygen_sbt.resize(1);
        miss_sbt.resize(1);
        hit_sbt.resize(1);
        cuda_check(
            cudaMemcpy(raygen_sbt.data(), &raygen_record, sizeof(raygen_record), cudaMemcpyHostToDevice),
            "upload raygen SBT record");
        cuda_check(
            cudaMemcpy(miss_sbt.data(), &miss_record, sizeof(miss_record), cudaMemcpyHostToDevice),
            "upload miss SBT record");
        cuda_check(
            cudaMemcpy(hit_sbt.data(), &hit_record, sizeof(hit_record), cudaMemcpyHostToDevice),
            "upload hit SBT record");

        sbt = {};
        sbt.raygenRecord = raygen_sbt.address();
        sbt.missRecordBase = miss_sbt.address();
        sbt.missRecordStrideInBytes = sizeof(EmptySbtRecord);
        sbt.missRecordCount = 1;
        sbt.hitgroupRecordBase = hit_sbt.address();
        sbt.hitgroupRecordStrideInBytes = sizeof(EmptySbtRecord);
        sbt.hitgroupRecordCount = 1;
    }

    OptixBuildInput triangle_build_input(CUdeviceptr& vertex_buffer) const {
        vertex_buffer = vertices.address();
        OptixBuildInput input{};
        input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        input.triangleArray.vertexStrideInBytes = sizeof(Vec3);
        input.triangleArray.numVertices = static_cast<unsigned int>(vertex_count);
        input.triangleArray.vertexBuffers = &vertex_buffer;
        input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        input.triangleArray.indexStrideInBytes = sizeof(Triangle);
        input.triangleArray.numIndexTriplets = static_cast<unsigned int>(triangle_count);
        input.triangleArray.indexBuffer = triangles.address();
        input.triangleArray.flags = &geometry_flags;
        input.triangleArray.numSbtRecords = 1;
        return input;
    }

    void build_gas(cudaStream_t stream) {
        CUdeviceptr vertex_buffer = 0;
        OptixBuildInput input = triangle_build_input(vertex_buffer);
        OptixAccelBuildOptions options{};
        options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        options.operation = OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes sizes{};
        optix_check(
            optixAccelComputeMemoryUsage(context, &options, &input, 1, &sizes),
            "compute Bone-Guided Ray Projection GAS memory");
        const std::size_t temporary_size = std::max(sizes.tempSizeInBytes, sizes.tempUpdateSizeInBytes);
        gas_temporary.resize(std::max<std::size_t>(temporary_size, 1));
        gas_output.resize(std::max<std::size_t>(sizes.outputSizeInBytes, 1));
        gas_update_temporary_size = sizes.tempUpdateSizeInBytes;
        optix_check(
            optixAccelBuild(
                context,
                reinterpret_cast<CUstream>(stream),
                &options,
                &input,
                1,
                gas_temporary.address(),
                gas_temporary.size(),
                gas_output.address(),
                gas_output.size(),
                &gas_handle,
                nullptr,
                0),
            "build Bone-Guided Ray Projection GAS");
    }

    void update_gas(cudaStream_t stream) {
        if (gas_handle == 0) {
            throw std::logic_error("Bone-Guided Ray Projection mesh has not been set");
        }
        CUdeviceptr vertex_buffer = 0;
        OptixBuildInput input = triangle_build_input(vertex_buffer);
        OptixAccelBuildOptions options{};
        options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        options.operation = OPTIX_BUILD_OPERATION_UPDATE;
        optix_check(
            optixAccelBuild(
                context,
                reinterpret_cast<CUstream>(stream),
                &options,
                &input,
                1,
                gas_temporary.address(),
                std::max<std::size_t>(gas_update_temporary_size, 1),
                gas_output.address(),
                gas_output.size(),
                &gas_handle,
                nullptr,
                0),
            "update Bone-Guided Ray Projection GAS");
    }

    ProjectionOptions resolved_options(const ProjectionOptions& requested) const {
        validate_options(requested);
        ProjectionOptions result = requested;
        if (result.max_projection_distance == 0.0f) {
            result.max_projection_distance = std::max(0.1f, 1.25f * maximum_mesh_diagonal);
        }
        if (!(result.max_projection_distance > result.ray_epsilon)) {
            throw std::invalid_argument("Projection distance must be greater than ray epsilon");
        }
        return result;
    }

    void launch(
        const Query* device_queries,
        Result* device_results,
        std::size_t count,
        cudaStream_t stream,
        const ProjectionOptions& requested_options) {
        if (count == 0) {
            return;
        }
        if (gas_handle == 0 || vertex_count == 0 || triangle_count == 0) {
            throw std::logic_error("Bone-Guided Ray Projection mesh has not been set");
        }
        if (bone_count == 0) {
            throw std::logic_error("Bone-Guided Ray Projection bones have not been set");
        }
        if (device_queries == nullptr || device_results == nullptr) {
            throw std::invalid_argument("Device query/result pointer is null");
        }
        if (count > std::numeric_limits<std::uint32_t>::max()) {
            throw std::length_error("Too many Bone-Guided Ray Projection queries");
        }

        detail::LaunchParams values{};
        values.traversable = gas_handle;
        values.vertices = vertices.data();
        values.triangles = triangles.data();
        values.bones = bones.data();
        values.queries = device_queries;
        values.results = device_results;
        values.bone_count = static_cast<std::uint32_t>(bone_count);
        values.query_count = static_cast<std::uint32_t>(count);
        values.options = resolved_options(requested_options);
        cuda_check(
            cudaMemcpyAsync(
                launch_params.data(),
                &values,
                sizeof(values),
                cudaMemcpyHostToDevice,
                stream),
            "upload Bone-Guided Ray Projection launch parameters");
        optix_check(
            optixLaunch(
                pipeline,
                reinterpret_cast<CUstream>(stream),
                launch_params.address(),
                sizeof(detail::LaunchParams),
                &sbt,
                static_cast<unsigned int>(count),
                1,
                1),
            "launch Bone-Guided Ray Projection");
    }

    int device = 0;
    std::string device_name;
    cudaStream_t internal_stream = nullptr;
    OptixDeviceContext context = nullptr;
    OptixModule module = nullptr;
    OptixProgramGroup raygen_group = nullptr;
    OptixProgramGroup miss_group = nullptr;
    OptixProgramGroup hit_group = nullptr;
    OptixPipeline pipeline = nullptr;
    OptixPipelineCompileOptions pipeline_options{};
    OptixShaderBindingTable sbt{};
    OptixTraversableHandle gas_handle = 0;
    unsigned int geometry_flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;

    DeviceBuffer<Vec3> vertices;
    DeviceBuffer<Triangle> triangles;
    DeviceBuffer<BoneSegment> bones;
    DeviceBuffer<std::byte> gas_temporary;
    DeviceBuffer<std::byte> gas_output;
    DeviceBuffer<detail::LaunchParams> launch_params;
    DeviceBuffer<EmptySbtRecord> raygen_sbt;
    DeviceBuffer<EmptySbtRecord> miss_sbt;
    DeviceBuffer<EmptySbtRecord> hit_sbt;
    DeviceBuffer<Query> host_queries;
    DeviceBuffer<Result> host_results;

    std::size_t vertex_count = 0;
    std::size_t triangle_count = 0;
    std::size_t bone_count = 0;
    std::size_t gas_update_temporary_size = 0;
    float maximum_mesh_diagonal = 0.0f;
};

Projector::Projector(int cuda_device) : impl_(std::make_unique<Impl>(cuda_device)) {}
Projector::~Projector() = default;
Projector::Projector(Projector&&) noexcept = default;
Projector& Projector::operator=(Projector&&) noexcept = default;

void Projector::set_mesh(
    std::span<const Vec3> vertices,
    std::span<const Triangle> triangles) {
    if (vertices.empty() || triangles.empty()) {
        throw std::invalid_argument("Bone-Guided Ray Projection mesh must not be empty");
    }
    if (vertices.size() > std::numeric_limits<std::uint32_t>::max() ||
        triangles.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("Bone-Guided Ray Projection mesh is too large");
    }
    for (const Vec3 vertex : vertices) {
        if (!finite(vertex)) {
            throw std::invalid_argument("Bone-Guided Ray Projection mesh contains NaN or Inf");
        }
    }
    for (const Triangle triangle : triangles) {
        if (triangle.x >= vertices.size() || triangle.y >= vertices.size() ||
            triangle.z >= vertices.size()) {
            throw std::invalid_argument("Bone-Guided Ray Projection triangle index is out of range");
        }
    }

    impl_->activate();
    impl_->vertex_count = vertices.size();
    impl_->triangle_count = triangles.size();
    impl_->vertices.resize(vertices.size());
    impl_->triangles.resize(triangles.size());
    cuda_check(
        cudaMemcpyAsync(
            impl_->vertices.data(),
            vertices.data(),
            vertices.size_bytes(),
            cudaMemcpyHostToDevice,
            impl_->internal_stream),
        "upload Bone-Guided Ray Projection vertices");
    cuda_check(
        cudaMemcpyAsync(
            impl_->triangles.data(),
            triangles.data(),
            triangles.size_bytes(),
            cudaMemcpyHostToDevice,
            impl_->internal_stream),
        "upload Bone-Guided Ray Projection triangles");
    impl_->maximum_mesh_diagonal = std::max(mesh_diagonal(vertices), 1.0e-4f);
    impl_->build_gas(impl_->internal_stream);
    cuda_check(
        cudaStreamSynchronize(impl_->internal_stream),
        "synchronize Bone-Guided Ray Projection mesh build");
}

void Projector::update_mesh(std::span<const Vec3> vertices) {
    if (vertices.size() != impl_->vertex_count) {
        throw std::invalid_argument("Bone-Guided Ray Projection vertex count changed");
    }
    for (const Vec3 vertex : vertices) {
        if (!finite(vertex)) {
            throw std::invalid_argument("Bone-Guided Ray Projection mesh contains NaN or Inf");
        }
    }
    impl_->activate();
    cuda_check(
        cudaMemcpyAsync(
            impl_->vertices.data(),
            vertices.data(),
            vertices.size_bytes(),
            cudaMemcpyHostToDevice,
            impl_->internal_stream),
        "update Bone-Guided Ray Projection vertices");
    impl_->maximum_mesh_diagonal = std::max(
        impl_->maximum_mesh_diagonal, std::max(mesh_diagonal(vertices), 1.0e-4f));
    impl_->update_gas(impl_->internal_stream);
    cuda_check(
        cudaStreamSynchronize(impl_->internal_stream),
        "synchronize Bone-Guided Ray Projection mesh update");
}

void Projector::update_mesh_device(
    const Vec3* device_vertices,
    std::size_t vertex_count,
    cudaStream_t stream) {
    if (vertex_count != impl_->vertex_count || device_vertices == nullptr) {
        throw std::invalid_argument("Bone-Guided Ray Projection device vertex input is invalid");
    }
    impl_->activate();
    cuda_check(
        cudaMemcpyAsync(
            impl_->vertices.data(),
            device_vertices,
            vertex_count * sizeof(Vec3),
            cudaMemcpyDeviceToDevice,
            stream),
        "copy Bone-Guided Ray Projection device vertices");
    impl_->update_gas(stream);
}

void Projector::set_bones(std::span<const BoneSegment> bones) {
    if (bones.empty()) {
        throw std::invalid_argument("Bone-Guided Ray Projection guide set must not be empty");
    }
    bool any_enabled = false;
    for (const BoneSegment& bone : bones) {
        if (!finite(bone.head) || !finite(bone.tail)) {
            throw std::invalid_argument("Bone-Guided Ray Projection guide contains NaN or Inf");
        }
        any_enabled = any_enabled || bone.enabled != 0;
    }
    if (!any_enabled) {
        throw std::invalid_argument("Bone-Guided Ray Projection guide set has no enabled bone");
    }
    if (bones.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("Too many Bone-Guided Ray Projection bones");
    }
    impl_->activate();
    impl_->bone_count = bones.size();
    impl_->bones.resize(bones.size());
    cuda_check(
        cudaMemcpyAsync(
            impl_->bones.data(),
            bones.data(),
            bones.size_bytes(),
            cudaMemcpyHostToDevice,
            impl_->internal_stream),
        "upload Bone-Guided Ray Projection bones");
    cuda_check(
        cudaStreamSynchronize(impl_->internal_stream),
        "synchronize Bone-Guided Ray Projection bones");
}

void Projector::update_bones(std::span<const BoneSegment> bones) {
    if (bones.size() != impl_->bone_count) {
        throw std::invalid_argument("Bone-Guided Ray Projection bone count changed; call set_bones");
    }
    for (const BoneSegment& bone : bones) {
        if (!finite(bone.head) || !finite(bone.tail)) {
            throw std::invalid_argument("Bone-Guided Ray Projection guide contains NaN or Inf");
        }
    }
    impl_->activate();
    cuda_check(
        cudaMemcpyAsync(
            impl_->bones.data(),
            bones.data(),
            bones.size_bytes(),
            cudaMemcpyHostToDevice,
            impl_->internal_stream),
        "update Bone-Guided Ray Projection bones");
    cuda_check(
        cudaStreamSynchronize(impl_->internal_stream),
        "synchronize Bone-Guided Ray Projection bone update");
}

void Projector::update_bones_device(
    const BoneSegment* device_bones,
    std::size_t bone_count,
    cudaStream_t stream) {
    if (bone_count != impl_->bone_count || device_bones == nullptr) {
        throw std::invalid_argument("Bone-Guided Ray Projection device bone input is invalid");
    }
    impl_->activate();
    cuda_check(
        cudaMemcpyAsync(
            impl_->bones.data(),
            device_bones,
            bone_count * sizeof(BoneSegment),
            cudaMemcpyDeviceToDevice,
            stream),
        "copy Bone-Guided Ray Projection device bones");
}

std::vector<Result> Projector::project(
    std::span<const Query> queries,
    const ProjectionOptions& options) {
    std::vector<Result> results(queries.size());
    project(queries, results, options);
    return results;
}

void Projector::project(
    std::span<const Query> queries,
    std::span<Result> results,
    const ProjectionOptions& options) {
    if (queries.size() != results.size()) {
        throw std::invalid_argument("Bone-Guided Ray Projection result count does not match queries");
    }
    validate_options(options);
    if (queries.empty()) {
        return;
    }
    for (const Query& query : queries) {
        if (!finite(query.point)) {
            throw std::invalid_argument("Bone-Guided Ray Projection query contains NaN or Inf");
        }
    }
    impl_->activate();
    impl_->host_queries.ensure_capacity(queries.size());
    impl_->host_results.ensure_capacity(results.size());
    cuda_check(
        cudaMemcpyAsync(
            impl_->host_queries.data(),
            queries.data(),
            queries.size_bytes(),
            cudaMemcpyHostToDevice,
            impl_->internal_stream),
        "upload Bone-Guided Ray Projection queries");
    impl_->launch(
        impl_->host_queries.data(),
        impl_->host_results.data(),
        queries.size(),
        impl_->internal_stream,
        options);
    cuda_check(
        cudaMemcpyAsync(
            results.data(),
            impl_->host_results.data(),
            results.size_bytes(),
            cudaMemcpyDeviceToHost,
            impl_->internal_stream),
        "download Bone-Guided Ray Projection results");
    cuda_check(
        cudaStreamSynchronize(impl_->internal_stream),
        "synchronize Bone-Guided Ray Projection queries");
}

void Projector::project_device(
    const Query* device_queries,
    Result* device_results,
    std::size_t query_count,
    cudaStream_t stream,
    const ProjectionOptions& options) {
    impl_->activate();
    impl_->launch(device_queries, device_results, query_count, stream, options);
}

std::size_t Projector::vertex_count() const noexcept { return impl_->vertex_count; }
std::size_t Projector::triangle_count() const noexcept { return impl_->triangle_count; }
std::size_t Projector::bone_count() const noexcept { return impl_->bone_count; }
int Projector::cuda_device() const noexcept { return impl_->device; }
const std::string& Projector::device_name() const noexcept { return impl_->device_name; }

}  // namespace bgrp
