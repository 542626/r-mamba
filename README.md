# R-Mamba: Orthogonal Manifold Unrolling and Curvature-Guided State Space Modeling for Low-Overlap 3D Point Cloud Registration

Official repository for the paper **"R-Mamba: Orthogonal Manifold Unrolling and Curvature-Guided State Space Modeling for Low-Overlap 3D Point Cloud Registration"**.

> **Status:** Under review. The full source code, training/evaluation scripts, and pretrained checkpoints will be publicly released upon acceptance of the paper.

## Overview

R-Mamba replaces stacked $O(N^2)$ graph/attention bottlenecks in 3D point cloud registration with a lightweight ($1.408\text{M}$-parameter) geometry-guided bidirectional Cross-Mamba bottleneck, combining:

- **CCIA**: Single-head Coarse Cross-Cloud Interaction and Anchoring (entropy-guided virtual anchoring + zero-initialized Top-16 pre-fusion).
- **Spectral Orthogonalization & Fast-NS**: 3-step Newton–Schulz orthogonalization with training-free 6-step deterministic power iteration at inference and 5-D Continuous Positional Encoding.
- **Domain-Adaptive Spiral OMU**: Anchor-centered Snake-Ring serialization using geodesic radii indoors (3DMatch/3DLoMatch) and Euclidean radii outdoors (KITTI).
- **Seam-at-Anchor Bidirectional Cross-Mamba**: Source-sequence reversal for $O(1)$ overlap-core separation with local spectral curvature-conditioned discretization.

## Release Plan

- [ ] Training and evaluation code for 3DMatch / 3DLoMatch
- [ ] Training and zero-shot cross-distance ($10\,\text{m}$ / $20\,\text{m}$ / $30\,\text{m}$) evaluation code for KITTI Odometry
- [ ] Pretrained checkpoints (`R-Mamba-T`, `R-Mamba-S`, `R-Mamba-B`)
- [ ] Fast-NS inference & bottleneck profiling scripts

## Contact

For questions regarding this work, please contact the corresponding author or open an issue once the code is released.
