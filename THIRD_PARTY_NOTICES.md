# Third-party notices

ADMM-Hair source code is licensed under the MIT License.

## pybind11

The native Python binding uses pybind11, distributed under a BSD-style license.
See <https://github.com/pybind/pybind11/blob/master/LICENSE>.

## NVIDIA CUDA Toolkit

The Windows binary is built with the NVIDIA CUDA Toolkit and statically links
the CUDA Runtime. NVIDIA CUDA components are governed by the NVIDIA CUDA
Toolkit End User License Agreement, not the ADMM-Hair MIT License. See the
`LICENSE` and `NOTICE` files installed with the CUDA Toolkit.

No NVIDIA DLL is bundled in the Blender Extension ZIP. A compatible NVIDIA
driver is required at runtime.

## NVIDIA OptiX SDK

The standalone `bone_guided_ray_projection` component and ADMM-Hair native
module are built against the NVIDIA OptiX SDK headers and load the OptiX
implementation supplied by the NVIDIA display driver. The SDK and driver remain
governed by NVIDIA's license terms. The OptiX SDK is not vendored in this
repository or the Blender Extension ZIP.
