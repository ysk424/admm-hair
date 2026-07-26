#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cfloat>

namespace admm {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kEpsilon = 1.0e-8f;

struct Vec3 {
    float x, y, z;

    __host__ __device__ Vec3() : x(0), y(0), z(0) {}
    __host__ __device__ Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    __host__ __device__ explicit Vec3(float value) : x(value), y(value), z(value) {}
};

__host__ __device__ inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__host__ __device__ inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__host__ __device__ inline Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }
__host__ __device__ inline Vec3 operator*(Vec3 a, float s) { return {a.x*s, a.y*s, a.z*s}; }
__host__ __device__ inline Vec3 operator*(float s, Vec3 a) { return a*s; }
__host__ __device__ inline Vec3 operator/(Vec3 a, float s) { return a*(1.0f/s); }
__host__ __device__ inline Vec3& operator+=(Vec3& a, Vec3 b) { a=a+b; return a; }
__host__ __device__ inline Vec3& operator-=(Vec3& a, Vec3 b) { a=a-b; return a; }

__host__ __device__ inline float dot(Vec3 a, Vec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__host__ __device__ inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
__host__ __device__ inline float length_squared(Vec3 a) { return dot(a,a); }
__host__ __device__ inline float length(Vec3 a) { return sqrtf(length_squared(a)); }
__host__ __device__ inline Vec3 normalize_or(Vec3 a, Vec3 fallback) {
    const float n2=length_squared(a); return n2>kEpsilon*kEpsilon ? a*rsqrtf(n2) : fallback;
}
__host__ __device__ inline float clampf(float v,float lo,float hi){return fminf(hi,fmaxf(lo,v));}
__host__ __device__ inline Vec3 min_vec(Vec3 a,Vec3 b){return {fminf(a.x,b.x),fminf(a.y,b.y),fminf(a.z,b.z)};}
__host__ __device__ inline Vec3 max_vec(Vec3 a,Vec3 b){return {fmaxf(a.x,b.x),fmaxf(a.y,b.y),fmaxf(a.z,b.z)};}

struct Int3 { int x,y,z; };

struct DeviceDiagnostics {
    int body_contacts;
    int clothes_contacts;
    int nan_inf;
    int traversal_overflow;
    unsigned long long bone_guided_queries;
    unsigned int max_penetration_bits;
    unsigned int max_joint_gap_bits;
    unsigned int max_bend_error_bits;
    unsigned int max_tangent_error_bits;
    unsigned int max_output_center_error_bits;
};

__device__ inline void atomic_max_positive(unsigned int* address,float value){
    if(value>=0.0f && isfinite(value)) atomicMax(address,__float_as_uint(value));
}

} // namespace admm
