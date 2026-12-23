"""Stackless roped BVH builder for GPU Triton raycasting.

Every node is laid out in DFS preorder:
- Internal node `i`: if ray hits AABB, go to `hit_next[i] = i + 1`; if miss, go to `miss_next[i]`.
- Leaf node `i`: test triangles `[tri_start[i], tri_start[i] + tri_count[i])`, then unconditionally
  advance to `miss_next[i]` (so `hit_next[i] = miss_next[i]`).
- Traversal terminates when `node < 0`.

Zero per-thread stack memory is needed on the GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import MeshBuffers


@dataclass
class RopedBVH:
    node_min: np.ndarray  # (M, 3) float32
    node_max: np.ndarray  # (M, 3) float32
    hit_next: np.ndarray  # (M,) int32
    miss_next: np.ndarray  # (M,) int32
    tri_start: np.ndarray  # (M,) int32
    tri_count: np.ndarray  # (M,) int32
    # Reordered triangle data in leaf-contiguous order
    v0: np.ndarray  # (N, 3) float32
    e1: np.ndarray  # (N, 3) float32  (v1 - v0)
    e2: np.ndarray  # (N, 3) float32  (v2 - v0)
    normal: np.ndarray  # (N, 3) float32
    uv0: np.ndarray  # (N, 2) float32
    duv1: np.ndarray  # (N, 2) float32 (uv1 - uv0)
    duv2: np.ndarray  # (N, 2) float32 (uv2 - uv0)
    instance_id: np.ndarray  # (N,) int32
    class_id: np.ndarray  # (N,) uint8
    surface_id: np.ndarray  # (N,) int32


def build_roped_bvh(mesh: MeshBuffers, max_leaf_tris: int = 4) -> RopedBVH:
    n = len(mesh)
    if n == 0:
        return RopedBVH(
            node_min=np.zeros((1, 3), dtype=np.float32),
            node_max=np.zeros((1, 3), dtype=np.float32),
            hit_next=np.array([-1], dtype=np.int32),
            miss_next=np.array([-1], dtype=np.int32),
            tri_start=np.array([0], dtype=np.int32),
            tri_count=np.array([0], dtype=np.int32),
            v0=np.zeros((0, 3), dtype=np.float32),
            e1=np.zeros((0, 3), dtype=np.float32),
            e2=np.zeros((0, 3), dtype=np.float32),
            normal=np.zeros((0, 3), dtype=np.float32),
            uv0=np.zeros((0, 2), dtype=np.float32),
            duv1=np.zeros((0, 2), dtype=np.float32),
            duv2=np.zeros((0, 2), dtype=np.float32),
            instance_id=np.zeros((0,), dtype=np.int32),
            class_id=np.zeros((0,), dtype=np.uint8),
            surface_id=np.zeros((0,), dtype=np.int32),
        )

    tri_min = np.minimum(np.minimum(mesh.v0, mesh.v1), mesh.v2)
    tri_max = np.maximum(np.maximum(mesh.v0, mesh.v1), mesh.v2)
    centroids = (mesh.v0 + mesh.v1 + mesh.v2) / 3.0

    # Recursive tree construction with binned SAH / longest-axis median split
    nodes_min: list[np.ndarray] = []
    nodes_max: list[np.ndarray] = []
    nodes_left: list[int] = []
    nodes_right: list[int] = []
    nodes_tri_start: list[int] = []
    nodes_tri_count: list[int] = []
    ordered_indices: list[int] = []

    def build_node(idxs: np.ndarray) -> int:
        node_id = len(nodes_min)
        bmin = tri_min[idxs].min(axis=0)
        bmax = tri_max[idxs].max(axis=0)
        nodes_min.append(bmin)
        nodes_max.append(bmax)
        nodes_left.append(-1)
        nodes_right.append(-1)
        nodes_tri_start.append(0)
        nodes_tri_count.append(0)

        count = len(idxs)
        if count <= max_leaf_tris:
            nodes_tri_start[node_id] = len(ordered_indices)
            nodes_tri_count[node_id] = count
            ordered_indices.extend(idxs.tolist())
            return node_id

        c_pts = centroids[idxs]
        c_min = c_pts.min(axis=0)
        c_max = c_pts.max(axis=0)
        extent = c_max - c_min
        axis = int(np.argmax(extent))

        if extent[axis] < 1e-6:
            mid = count // 2
            left_idxs = idxs[:mid]
            right_idxs = idxs[mid:]
        else:
            # 8-bin SAH sweep along the longest centroid axis
            n_bins = 8
            best_cost = float("inf")
            best_split = None
            vals = c_pts[:, axis]
            edges = np.linspace(c_min[axis], c_max[axis], n_bins + 1)[1:-1]
            for s_val in edges:
                mask = vals < s_val
                nl = int(mask.sum())
                nr = count - nl
                if nl == 0 or nr == 0:
                    continue
                lmin = tri_min[idxs[mask]].min(axis=0)
                lmax = tri_max[idxs[mask]].max(axis=0)
                rmin = tri_min[idxs[~mask]].min(axis=0)
                rmax = tri_max[idxs[~mask]].max(axis=0)
                ld = lmax - lmin
                rd = rmax - rmin
                la = float(ld[0] * ld[1] + ld[1] * ld[2] + ld[2] * ld[0])
                ra = float(rd[0] * rd[1] + rd[1] * rd[2] + rd[2] * rd[0])
                cost = nl * la + nr * ra
                if cost < best_cost:
                    best_cost = cost
                    best_split = mask
            if best_split is None:
                order = np.argsort(vals)
                mid = count // 2
                left_idxs = idxs[order[:mid]]
                right_idxs = idxs[order[mid:]]
            else:
                left_idxs = idxs[best_split]
                right_idxs = idxs[~best_split]

        # Preorder invariant: left child is IMMEDIATELY node_id + 1!
        left_id = build_node(left_idxs)
        right_id = build_node(right_idxs)
        assert left_id == node_id + 1
        nodes_left[node_id] = left_id
        nodes_right[node_id] = right_id
        return node_id

    build_node(np.arange(n, dtype=np.int32))

    m = len(nodes_min)
    hit_next = np.full(m, -1, dtype=np.int32)
    miss_next = np.full(m, -1, dtype=np.int32)

    def assign_ropes(node_id: int, escape: int) -> None:
        miss_next[node_id] = escape
        if nodes_tri_count[node_id] > 0:
            hit_next[node_id] = escape
        else:
            left_id = nodes_left[node_id]
            right_id = nodes_right[node_id]
            hit_next[node_id] = left_id
            assign_ropes(left_id, right_id)
            assign_ropes(right_id, escape)

    assign_ropes(0, -1)

    perm = np.asarray(ordered_indices, dtype=np.int32)
    v0 = mesh.v0[perm]
    v1 = mesh.v1[perm]
    v2 = mesh.v2[perm]
    uv0 = mesh.uv0[perm]
    uv1 = mesh.uv1[perm]
    uv2 = mesh.uv2[perm]

    return RopedBVH(
        node_min=np.stack(nodes_min, axis=0).astype(np.float32),
        node_max=np.stack(nodes_max, axis=0).astype(np.float32),
        hit_next=hit_next,
        miss_next=miss_next,
        tri_start=np.asarray(nodes_tri_start, dtype=np.int32),
        tri_count=np.asarray(nodes_tri_count, dtype=np.int32),
        v0=v0,
        e1=(v1 - v0).astype(np.float32),
        e2=(v2 - v0).astype(np.float32),
        normal=mesh.normal[perm],
        uv0=uv0,
        duv1=(uv1 - uv0).astype(np.float32),
        duv2=(uv2 - uv0).astype(np.float32),
        instance_id=mesh.instance_id[perm],
        class_id=mesh.class_id[perm],
        surface_id=mesh.surface_id[perm],
    )
