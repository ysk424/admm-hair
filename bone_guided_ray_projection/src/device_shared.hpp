#pragma once

#include "bgrp/types.hpp"

#include <optix_types.h>

#include <cstdint>

namespace bgrp::detail {

struct LaunchParams {
    OptixTraversableHandle traversable = 0;
    const Vec3* vertices = nullptr;
    const Triangle* triangles = nullptr;
    const BoneSegment* bones = nullptr;
    const Query* queries = nullptr;
    Result* results = nullptr;
    std::uint32_t bone_count = 0;
    std::uint32_t query_count = 0;
    ProjectionOptions options{};
};

}  // namespace bgrp::detail
