# ADMM-Hair 0.1.0 — Particle ADMM / Predictive BGRP Specification

Status: implemented in `native/src/admm_simulator.cu`.

This document is the v0.1.0 implementation contract. The solver is a true
**Alternating Direction Method of Multipliers** local–global loop on a particle
chain, with predictive Bone-Guided Ray Projection (BGRP) contacts. It is
inspired by Daviet (SIGGRAPH 2023) *Interactive Hair Simulation on the GPU using
ADMM*, simplified for v0.1:

- Particle positions only (no Discrete Elastic Rod material frames / twist yet)
- Stretch and bend as soft edge-length ADMM blocks
- Body/Clothes contact as feasible local projections (BGRP), not full Coulomb
  local cone projections
- No hair–hair self-contact

## 1. Solver invariants

1. Each Blender Curves point is one particle.
2. Output points are the accepted particle positions.
3. Consecutive points form stretch edges with rest length.
4. Every three consecutive active points form a bend chord with rest distance.
5. Each ADMM iteration does **local → global → dual** for elasticity, then
   contact projections.
6. Dual variables \(u\) and local targets \(z\) are stored per stretch and bend.
7. Body/Clothes candidates use predictive BGRP (start feature + end plane).
8. Same-color contact constraints do not share particles (2-color segments).
9. Non-finite inputs are rejected before entering persistent GPU state.

## 2. ADMM elasticity (definition)

For each stretch (or bend) edge \((a,b)\):

\[
r = (x_b - x_a) - z + u
\]

with Augmented Lagrangian term \(\frac{\rho}{2}\|r\|^2\).

### Local step

\[
p = (x_b - x_a) + u,\quad
|z| = \frac{\rho\,|p| + k\,L}{\rho + k},\quad
z = |z|\,\frac{p}{|p|}
\]

where \(L\) is rest length and \(k\) is stretch or bend stiffness.

### Global step (Jacobi diagonal of \(M + \rho A^\top A\))

\[
(m_i + w_i)\,x_i = m_i\,y_i + \text{rhs}_i
\]

where \(y_i\) is the inertial target from semi-implicit Euler prediction,
\(w_i = \sum \rho\) over adjacent elastic constraints, and \(\text{rhs}_i\)
collects neighbor and \((z-u)\) terms.

Kinematic pins (\(w^{-1}=0\)) are not updated by the global step.

### Dual ascent

\[
u \leftarrow u + (x_b - x_a) - z
\]

Penalty \(\rho\) for stretch defaults to \(\max(k_{\text{stretch}}, 1)\).
Bend uses \(\max(0.1\,k_{\text{stretch}}, k_{\text{bend}}, 1)\).

## 3. One substep

```text
1. BGRP start query (feature capture)
2. Advance colliders to substep end
3. Integrate: gravity, damping, clamp → set inertial_target y
4. Reset duals u,z only at the start of the substep solve batch
5. Main ADMM iterations:
     pin targets
     local stretch/bend
     global mass consensus
     dual ascent
     predictive BGRP contact projection
6. Candidate repair: re-query end features; continue ADMM + start/end contacts
7. Reconstruct velocity; filter inward normal velocity + friction
```

## 4. Public API

Native module: `_admm_native_0_1_0`  
Native ABI / cache: `0.1.0`  
High-level API matches the previous BGRP hair add-ons (points, offsets, body,
clothes, pins, advance / project_initial / reconcile_display).

## 5. Out of scope for 0.1.0

- Discrete Elastic Rod twist / material frames
- Full Coulomb ADMM contact cones (stick–slip analytical tests)
- Hair–hair self-contact
- Exact multi-sweep global linear solve (single Jacobi sweep per iteration)
