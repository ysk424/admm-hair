# ADMM-Hair 0.1.0

ADMM-Hair is a Blender 5.2 Windows extension for cached NVIDIA CUDA hair
simulation. The solver is a particle-chain **ADMM** (Alternating Direction
Method of Multipliers) core with predictive Bone-Guided Ray Projection (BGRP)
contacts.

It reuses the BGRP / Blender pipeline from the bgrp-xpbd skeleton **without
modifying** the original `bgrp` or `bgrp-xpbd` trees. The dynamics core is new:
local projections, a mass-weighted global step, and dual ascent per stretch and
bend edge — so the product is ADMM by construction (see
[`ADMM_IMPLEMENTATION_SPEC.md`](ADMM_IMPLEMENTATION_SPEC.md)).

Inspired by Daviet, *Interactive Hair Simulation on the GPU using ADMM*
(SIGGRAPH 2023). v0.1.0 does not implement full Discrete Elastic Rods (no twist
frames) or hair–hair contact; those are later targets.

Each evaluated Curves point is a particle. Stretch and bend are soft
edge-length ADMM blocks. Leading points may be kinematic so Surface Deform root
direction survives. Output is the accepted particle pose.

## Predictive collision

Default collision uses NVIDIA OptiX through the bundled
[`bone_guided_ray_projection`](bone_guided_ray_projection/README.md) library.
Active hair segments are sampled along their axis. At substep start BGRP returns
surface features; the solver advances those features and constrains the
candidate pose before it can cross the contact shell.

## Current scope

- Hair: one Blender `CURVES` object with independent linear strands
- Body: one animated closed mesh with deform-bone guides
- Clothes: optional; Mesh Cache clothes may reuse Body guides
- Body/Clothes contact: yes
- Hair–hair self-contact: no
- DER twist: no

## Build and test

Requirements:

- Visual Studio 2022 Build Tools
- CMake 3.28 or newer
- CUDA Toolkit 12.9
- NVIDIA OptiX SDK 9.1
- R590 or newer NVIDIA display driver
- Blender 5.2 bundled Python 3.13 with NumPy and pybind11

```powershell
.\tools\build_release.ps1 -SkipBenchmark
```

This builds `_admm_native_0_1_0.cp313-win_amd64.pyd` and runs validation suites.

Create the installable extension ZIP:

```powershell
C:\Users\azoo\git\build_windows_Release_x64_vc17_Release\bin\blender.exe `
  --command extension build --source-dir . `
  --output-filepath .\dist\admm_hair-0.1.0.zip
```

## Use

Install the ZIP, open **ADMM-Hair** in the 3D View sidebar, select Hair, Body,
and optionally Clothes. Set Start/End frames and **Bake Simulation**. Cached
frames restore on timeline playback.

## License

ADMM-Hair and the bundled BGRP source are MIT. The Windows module statically
links the CUDA Runtime and loads OptiX from the NVIDIA display driver. See
`THIRD_PARTY_NOTICES.md`.
