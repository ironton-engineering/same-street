"""GPU Triton 2-level raycaster (stackless roped static BVH + dynamic instance TLAS) and clay proxy renderer.

Produces the exact Frame Bundle v0 CUDA tensors (H x W, batchless) plus ray-traced sky_vis and
plain Lambert clay proxy RGB for EdenLive / greybox neural renderers.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

from .bvh import RopedBVH, build_roped_bvh
from .schema import WorldRecord


# Flat neutral-architectural clay colours per class_id (0..19) for render_proxy_rgb.
# Distinct enough for neural renderers to separate structure cleanly without garish neon hues.
_CLASS_CLAY_RGB = np.array(
    [
        [176, 190, 204],  # 0: sky (overridden by sky gradient)
        [148, 146, 140],  # 1: ground_walkable (pavement/stone)
        [72, 74, 78],     # 2: road_surface (wet asphalt)
        [52, 78, 96],     # 3: water
        [102, 98, 92],    # 4: boundary_barrier
        [156, 118, 102],  # 5: wall_exterior (warm terracotta/brick clay)
        [204, 198, 186],  # 6: wall_interior (plaster clay)
        [136, 122, 104],  # 7: floor_interior
        [218, 216, 210],  # 8: ceiling_interior
        [88, 92, 98],     # 9: roof
        [142, 96, 62],    # 10: door_openable (distinct timber tone)
        [96, 78, 66],     # 11: door_locked
        [112, 142, 158],  # 12: window
        [68, 70, 74],     # 13: overhead_structure
        [164, 136, 98],   # 14: furniture_proxy
        [184, 152, 84],   # 15: sign_proxy
        [178, 184, 188],  # 16: fixture_proxy
        [248, 234, 196],  # 17: light_fixture
        [116, 134, 152],  # 18: pedestrian
        [106, 116, 126],  # 19: vehicle
    ],
    dtype=np.float32,
) / 255.0


@triton.jit
def _raycast_bundle_kernel(
    # Output pointers (H * W)
    out_depth_ptr,
    out_normal_ptr,
    out_inst_ptr,
    out_cls_ptr,
    out_surf_ptr,
    out_uv_ptr,
    out_motion_ptr,
    out_sky_vis_ptr,
    # Static BVH pointers
    node_min_ptr,
    node_max_ptr,
    hit_next_ptr,
    miss_next_ptr,
    tri_start_ptr,
    tri_count_ptr,
    # Static triangles
    s_v0_ptr,
    s_e1_ptr,
    s_e2_ptr,
    s_n_ptr,
    s_uv0_ptr,
    s_duv1_ptr,
    s_duv2_ptr,
    s_inst_ptr,
    s_cls_ptr,
    s_surf_ptr,
    # Dynamic instances TLAS
    dyn_aabb_min_ptr,
    dyn_aabb_max_ptr,
    dyn_w2l_ptr,       # (D, 16)
    dyn_l2w_ptr,       # (D, 16)
    dyn_prev_l2w_ptr,  # (D, 16)
    dyn_tri_start_ptr,
    dyn_tri_count_ptr,
    # Dynamic local triangles
    d_v0_ptr,
    d_e1_ptr,
    d_e2_ptr,
    d_n_ptr,
    d_uv0_ptr,
    d_duv1_ptr,
    d_duv2_ptr,
    d_inst_ptr,
    d_cls_ptr,
    d_surf_ptr,
    # Camera scalars
    c2w_ptr,           # (16,)
    prev_w2c_ptr,      # (16,)
    fx,
    fy,
    cx,
    cy,
    sun_dx,
    sun_dy,
    sun_dz,
    H: tl.constexpr,
    W: tl.constexpr,
    N_DYN: tl.constexpr,
    HAS_STATIC: tl.constexpr,
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    offs_x = pid_x * TILE_W + tl.arange(0, TILE_W)
    offs_y = pid_y * TILE_H + tl.arange(0, TILE_H)
    px = offs_x[None, :]  # (1, TILE_W)
    py = offs_y[:, None]  # (TILE_H, 1)
    valid = (px < W) & (py < H)
    px_flat = tl.reshape(tl.broadcast_to(px, (TILE_H, TILE_W)), (TILE_H * TILE_W,))
    py_flat = tl.reshape(tl.broadcast_to(py, (TILE_H, TILE_W)), (TILE_H * TILE_W,))
    valid_flat = tl.reshape(valid, (TILE_H * TILE_W,))
    pix_idx = py_flat * W + px_flat

    # Load current c2w (row-major 4x4)
    r00 = tl.load(c2w_ptr + 0)
    r01 = tl.load(c2w_ptr + 1)
    r02 = tl.load(c2w_ptr + 2)
    ox = tl.load(c2w_ptr + 3)
    r10 = tl.load(c2w_ptr + 4)
    r11 = tl.load(c2w_ptr + 5)
    r12 = tl.load(c2w_ptr + 6)
    oy = tl.load(c2w_ptr + 7)
    r20 = tl.load(c2w_ptr + 8)
    r21 = tl.load(c2w_ptr + 9)
    r22 = tl.load(c2w_ptr + 10)
    oz = tl.load(c2w_ptr + 11)

    # Unnormalized camera-space ray with z_c = 1.0 -> ray t equals camera-space z depth!
    u_f = px_flat.to(tl.float32)
    v_f = py_flat.to(tl.float32)
    dcx = (u_f + 0.5 - cx) / fx
    dcy = (v_f + 0.5 - cy) / fy

    rdx = r00 * dcx + r01 * dcy + r02
    rdy = r10 * dcx + r11 * dcy + r12
    rdz = r20 * dcx + r21 * dcy + r22

    # Safe reciprocals for AABB slab tests
    eps = 1e-12
    inv_rdx = 1.0 / tl.where(tl.abs(rdx) < eps, tl.where(rdx >= 0.0, eps, -eps), rdx)
    inv_rdy = 1.0 / tl.where(tl.abs(rdy) < eps, tl.where(rdy >= 0.0, eps, -eps), rdy)
    inv_rdz = 1.0 / tl.where(tl.abs(rdz) < eps, tl.where(rdz >= 0.0, eps, -eps), rdz)

    INF = 1e30
    best_t = tl.full((TILE_H * TILE_W,), INF, dtype=tl.float32)
    best_nx = tl.zeros((TILE_H * TILE_W,), dtype=tl.float32)
    best_ny = tl.zeros((TILE_H * TILE_W,), dtype=tl.float32)
    best_nz = tl.zeros((TILE_H * TILE_W,), dtype=tl.float32)
    best_u = tl.zeros((TILE_H * TILE_W,), dtype=tl.float32)
    best_v = tl.zeros((TILE_H * TILE_W,), dtype=tl.float32)
    best_inst = tl.zeros((TILE_H * TILE_W,), dtype=tl.int32)
    best_cls = tl.zeros((TILE_H * TILE_W,), dtype=tl.int32)
    best_surf = tl.zeros((TILE_H * TILE_W,), dtype=tl.int32)
    best_prev_wx = tl.zeros((TILE_H * TILE_W,), dtype=tl.float32)
    best_prev_wy = tl.zeros((TILE_H * TILE_W,), dtype=tl.float32)
    best_prev_wz = tl.zeros((TILE_H * TILE_W,), dtype=tl.float32)

    # --- 1. Traverse static roped BVH ---
    if HAS_STATIC:
        node = tl.where(valid_flat, 0, -1)
        # Iterate while any thread in this coherent 8x8 tile still has a node to visit
        while tl.max(node, axis=0) >= 0:
            active = node >= 0
            safe_n = tl.where(active, node, 0)
            n3 = safe_n * 3

            bmin_x = tl.load(node_min_ptr + n3 + 0)
            bmin_y = tl.load(node_min_ptr + n3 + 1)
            bmin_z = tl.load(node_min_ptr + n3 + 2)
            bmax_x = tl.load(node_max_ptr + n3 + 0)
            bmax_y = tl.load(node_max_ptr + n3 + 1)
            bmax_z = tl.load(node_max_ptr + n3 + 2)

            tx0 = (bmin_x - ox) * inv_rdx
            tx1 = (bmax_x - ox) * inv_rdx
            ty0 = (bmin_y - oy) * inv_rdy
            ty1 = (bmax_y - oy) * inv_rdy
            tz0 = (bmin_z - oz) * inv_rdz
            tz1 = (bmax_z - oz) * inv_rdz

            tmin = tl.maximum(tl.maximum(tl.minimum(tx0, tx1), tl.minimum(ty0, ty1)), tl.minimum(tz0, tz1))
            tmax = tl.minimum(tl.minimum(tl.maximum(tx0, tx1), tl.maximum(ty0, ty1)), tl.maximum(tz0, tz1))
            box_hit = active & (tmax >= tl.maximum(tmin, 1e-4)) & (tmin < best_t)

            t_cnt = tl.load(tri_count_ptr + safe_n)
            t_start = tl.load(tri_start_ptr + safe_n)
            leaf_hit = box_hit & (t_cnt > 0)

            max_cnt = tl.max(tl.where(leaf_hit, t_cnt, 0), axis=0)
            k = 0
            while k < max_cnt:
                test = leaf_hit & (k < t_cnt)
                tid = tl.where(test, t_start + k, 0)
                t3 = tid * 3
                t2 = tid * 2

                v0x = tl.load(s_v0_ptr + t3 + 0)
                v0y = tl.load(s_v0_ptr + t3 + 1)
                v0z = tl.load(s_v0_ptr + t3 + 2)
                e1x = tl.load(s_e1_ptr + t3 + 0)
                e1y = tl.load(s_e1_ptr + t3 + 1)
                e1z = tl.load(s_e1_ptr + t3 + 2)
                e2x = tl.load(s_e2_ptr + t3 + 0)
                e2y = tl.load(s_e2_ptr + t3 + 1)
                e2z = tl.load(s_e2_ptr + t3 + 2)

                # Moller-Trumbore intersection
                px_v = rdy * e2z - rdz * e2y
                py_v = rdz * e2x - rdx * e2z
                pz_v = rdx * e2y - rdy * e2x
                det = e1x * px_v + e1y * py_v + e1z * pz_v
                safe_det = tl.where(tl.abs(det) < 1e-9, 1.0, det)
                inv_det = 1.0 / safe_det

                tvx = ox - v0x
                tvy = oy - v0y
                tvz = oz - v0z
                bu = (tvx * px_v + tvy * py_v + tvz * pz_v) * inv_det

                qvx = tvy * e1z - tvz * e1y
                qvy = tvz * e1x - tvx * e1z
                qvz = tvx * e1y - tvy * e1x
                bv = (rdx * qvx + rdy * qvy + rdz * qvz) * inv_det
                tt = (e2x * qvx + e2y * qvy + e2z * qvz) * inv_det

                hit = (
                    test
                    & (tl.abs(det) >= 1e-9)
                    & (bu >= -1e-6)
                    & (bv >= -1e-6)
                    & ((bu + bv) <= 1.0 + 1e-6)
                    & (tt > 1e-4)
                    & (tt < best_t)
                )

                nx = tl.load(s_n_ptr + t3 + 0)
                ny = tl.load(s_n_ptr + t3 + 1)
                nz = tl.load(s_n_ptr + t3 + 2)
                # Flip normal toward incoming ray if hitting backside of thin/double surface
                ndot = nx * rdx + ny * rdy + nz * rdz
                sign_n = tl.where(ndot > 0.0, -1.0, 1.0)
                nx = nx * sign_n
                ny = ny * sign_n
                nz = nz * sign_n

                uv0x = tl.load(s_uv0_ptr + t2 + 0)
                uv0y = tl.load(s_uv0_ptr + t2 + 1)
                du1x = tl.load(s_duv1_ptr + t2 + 0)
                du1y = tl.load(s_duv1_ptr + t2 + 1)
                du2x = tl.load(s_duv2_ptr + t2 + 0)
                du2y = tl.load(s_duv2_ptr + t2 + 1)
                hu = uv0x + bu * du1x + bv * du2x
                hv = uv0y + bu * du1y + bv * du2y

                inst_id = tl.load(s_inst_ptr + tid)
                cls_id = tl.load(s_cls_ptr + tid).to(tl.int32)
                surf_id = tl.load(s_surf_ptr + tid)

                best_t = tl.where(hit, tt, best_t)
                best_nx = tl.where(hit, nx, best_nx)
                best_ny = tl.where(hit, ny, best_ny)
                best_nz = tl.where(hit, nz, best_nz)
                best_u = tl.where(hit, hu, best_u)
                best_v = tl.where(hit, hv, best_v)
                best_inst = tl.where(hit, inst_id, best_inst)
                best_cls = tl.where(hit, cls_id, best_cls)
                best_surf = tl.where(hit, surf_id, best_surf)
                best_prev_wx = tl.where(hit, ox + tt * rdx, best_prev_wx)
                best_prev_wy = tl.where(hit, oy + tt * rdy, best_prev_wy)
                best_prev_wz = tl.where(hit, oz + tt * rdz, best_prev_wz)
                k += 1

            hn = tl.load(hit_next_ptr + safe_n)
            mn = tl.load(miss_next_ptr + safe_n)
            node = tl.where(active, tl.where(box_hit, hn, mn), -1)

    # --- 2. Test dynamic instances (doors, pedestrians, vehicles) ---
    for d_idx in range(N_DYN):
        d3 = d_idx * 3
        dbmin_x = tl.load(dyn_aabb_min_ptr + d3 + 0)
        dbmin_y = tl.load(dyn_aabb_min_ptr + d3 + 1)
        dbmin_z = tl.load(dyn_aabb_min_ptr + d3 + 2)
        dbmax_x = tl.load(dyn_aabb_max_ptr + d3 + 0)
        dbmax_y = tl.load(dyn_aabb_max_ptr + d3 + 1)
        dbmax_z = tl.load(dyn_aabb_max_ptr + d3 + 2)

        tx0 = (dbmin_x - ox) * inv_rdx
        tx1 = (dbmax_x - ox) * inv_rdx
        ty0 = (dbmin_y - oy) * inv_rdy
        ty1 = (dbmax_y - oy) * inv_rdy
        tz0 = (dbmin_z - oz) * inv_rdz
        tz1 = (dbmax_z - oz) * inv_rdz
        tmin = tl.maximum(tl.maximum(tl.minimum(tx0, tx1), tl.minimum(ty0, ty1)), tl.minimum(tz0, tz1))
        tmax = tl.minimum(tl.minimum(tl.maximum(tx0, tx1), tl.maximum(ty0, ty1)), tl.maximum(tz0, tz1))
        dyn_box_hit = valid_flat & (tmax >= tl.maximum(tmin, 1e-4)) & (tmin < best_t)

        if tl.max(dyn_box_hit.to(tl.int32), axis=0) > 0:
            base16 = d_idx * 16
            # Transform ray into dynamic instance's local space (note rigid transform preserves t!)
            w00 = tl.load(dyn_w2l_ptr + base16 + 0)
            w01 = tl.load(dyn_w2l_ptr + base16 + 1)
            w02 = tl.load(dyn_w2l_ptr + base16 + 2)
            w03 = tl.load(dyn_w2l_ptr + base16 + 3)
            w10 = tl.load(dyn_w2l_ptr + base16 + 4)
            w11 = tl.load(dyn_w2l_ptr + base16 + 5)
            w12 = tl.load(dyn_w2l_ptr + base16 + 6)
            w13 = tl.load(dyn_w2l_ptr + base16 + 7)
            w20 = tl.load(dyn_w2l_ptr + base16 + 8)
            w21 = tl.load(dyn_w2l_ptr + base16 + 9)
            w22 = tl.load(dyn_w2l_ptr + base16 + 10)
            w23 = tl.load(dyn_w2l_ptr + base16 + 11)

            lox = w00 * ox + w01 * oy + w02 * oz + w03
            loy = w10 * ox + w11 * oy + w12 * oz + w13
            loz = w20 * ox + w21 * oy + w22 * oz + w23

            lrdx = w00 * rdx + w01 * rdy + w02 * rdz
            lrdy = w10 * rdx + w11 * rdy + w12 * rdz
            lrdz = w20 * rdx + w21 * rdy + w22 * rdz

            # Current local-to-world rotation for normals
            l00 = tl.load(dyn_l2w_ptr + base16 + 0)
            l01 = tl.load(dyn_l2w_ptr + base16 + 1)
            l02 = tl.load(dyn_l2w_ptr + base16 + 2)
            l10 = tl.load(dyn_l2w_ptr + base16 + 4)
            l11 = tl.load(dyn_l2w_ptr + base16 + 5)
            l12 = tl.load(dyn_l2w_ptr + base16 + 6)
            l20 = tl.load(dyn_l2w_ptr + base16 + 8)
            l21 = tl.load(dyn_l2w_ptr + base16 + 9)
            l22 = tl.load(dyn_l2w_ptr + base16 + 10)

            # Previous local-to-world transform for exact dynamic motion vectors
            p00 = tl.load(dyn_prev_l2w_ptr + base16 + 0)
            p01 = tl.load(dyn_prev_l2w_ptr + base16 + 1)
            p02 = tl.load(dyn_prev_l2w_ptr + base16 + 2)
            p03 = tl.load(dyn_prev_l2w_ptr + base16 + 3)
            p10 = tl.load(dyn_prev_l2w_ptr + base16 + 4)
            p11 = tl.load(dyn_prev_l2w_ptr + base16 + 5)
            p12 = tl.load(dyn_prev_l2w_ptr + base16 + 6)
            p13 = tl.load(dyn_prev_l2w_ptr + base16 + 7)
            p20 = tl.load(dyn_prev_l2w_ptr + base16 + 8)
            p21 = tl.load(dyn_prev_l2w_ptr + base16 + 9)
            p22 = tl.load(dyn_prev_l2w_ptr + base16 + 10)
            p23 = tl.load(dyn_prev_l2w_ptr + base16 + 11)

            dt_start = tl.load(dyn_tri_start_ptr + d_idx)
            dt_cnt = tl.load(dyn_tri_count_ptr + d_idx)
            dk = 0
            while dk < dt_cnt:
                tid = dt_start + dk
                t3 = tid * 3
                t2 = tid * 2

                v0x = tl.load(d_v0_ptr + t3 + 0)
                v0y = tl.load(d_v0_ptr + t3 + 1)
                v0z = tl.load(d_v0_ptr + t3 + 2)
                e1x = tl.load(d_e1_ptr + t3 + 0)
                e1y = tl.load(d_e1_ptr + t3 + 1)
                e1z = tl.load(d_e1_ptr + t3 + 2)
                e2x = tl.load(d_e2_ptr + t3 + 0)
                e2y = tl.load(d_e2_ptr + t3 + 1)
                e2z = tl.load(d_e2_ptr + t3 + 2)

                px_v = lrdy * e2z - lrdz * e2y
                py_v = lrdz * e2x - lrdx * e2z
                pz_v = lrdx * e2y - lrdy * e2x
                det = e1x * px_v + e1y * py_v + e1z * pz_v
                safe_det = tl.where(tl.abs(det) < 1e-9, 1.0, det)
                inv_det = 1.0 / safe_det

                tvx = lox - v0x
                tvy = loy - v0y
                tvz = loz - v0z
                bu = (tvx * px_v + tvy * py_v + tvz * pz_v) * inv_det

                qvx = tvy * e1z - tvz * e1y
                qvy = tvz * e1x - tvx * e1z
                qvz = tvx * e1y - tvy * e1x
                bv = (lrdx * qvx + lrdy * qvy + lrdz * qvz) * inv_det
                tt = (e2x * qvx + e2y * qvy + e2z * qvz) * inv_det

                hit = (
                    dyn_box_hit
                    & (tl.abs(det) >= 1e-9)
                    & (bu >= -1e-6)
                    & (bv >= -1e-6)
                    & ((bu + bv) <= 1.0 + 1e-6)
                    & (tt > 1e-4)
                    & (tt < best_t)
                )

                lnx = tl.load(d_n_ptr + t3 + 0)
                lny = tl.load(d_n_ptr + t3 + 1)
                lnz = tl.load(d_n_ptr + t3 + 2)
                wnx = l00 * lnx + l01 * lny + l02 * lnz
                wny = l10 * lnx + l11 * lny + l12 * lnz
                wnz = l20 * lnx + l21 * lny + l22 * lnz
                ndot = wnx * rdx + wny * rdy + wnz * rdz
                sign_n = tl.where(ndot > 0.0, -1.0, 1.0)
                wnx = wnx * sign_n
                wny = wny * sign_n
                wnz = wnz * sign_n

                uv0x = tl.load(d_uv0_ptr + t2 + 0)
                uv0y = tl.load(d_uv0_ptr + t2 + 1)
                du1x = tl.load(d_duv1_ptr + t2 + 0)
                du1y = tl.load(d_duv1_ptr + t2 + 1)
                du2x = tl.load(d_duv2_ptr + t2 + 0)
                du2y = tl.load(d_duv2_ptr + t2 + 1)
                hu = uv0x + bu * du1x + bv * du2x
                hv = uv0y + bu * du1y + bv * du2y

                plx = lox + tt * lrdx
                ply = loy + tt * lrdy
                plz = loz + tt * lrdz
                pwx = p00 * plx + p01 * ply + p02 * plz + p03
                pwy = p10 * plx + p11 * ply + p12 * plz + p13
                pwz = p20 * plx + p21 * ply + p22 * plz + p23

                inst_id = tl.load(d_inst_ptr + tid)
                cls_id = tl.load(d_cls_ptr + tid).to(tl.int32)
                surf_id = tl.load(d_surf_ptr + tid)

                best_t = tl.where(hit, tt, best_t)
                best_nx = tl.where(hit, wnx, best_nx)
                best_ny = tl.where(hit, wny, best_ny)
                best_nz = tl.where(hit, wnz, best_nz)
                best_u = tl.where(hit, hu, best_u)
                best_v = tl.where(hit, hv, best_v)
                best_inst = tl.where(hit, inst_id, best_inst)
                best_cls = tl.where(hit, cls_id, best_cls)
                best_surf = tl.where(hit, surf_id, best_surf)
                best_prev_wx = tl.where(hit, pwx, best_prev_wx)
                best_prev_wy = tl.where(hit, pwy, best_prev_wy)
                best_prev_wz = tl.where(hit, pwz, best_prev_wz)
                dk += 1

    # --- 3. Compute exact pixel motion vector to previous frame: (u_prev - u_curr, v_prev - v_curr) ---
    is_hit = best_t < (INF * 0.5)
    pw00 = tl.load(prev_w2c_ptr + 0)
    pw01 = tl.load(prev_w2c_ptr + 1)
    pw02 = tl.load(prev_w2c_ptr + 2)
    pw03 = tl.load(prev_w2c_ptr + 3)
    pw10 = tl.load(prev_w2c_ptr + 4)
    pw11 = tl.load(prev_w2c_ptr + 5)
    pw12 = tl.load(prev_w2c_ptr + 6)
    pw13 = tl.load(prev_w2c_ptr + 7)
    pw20 = tl.load(prev_w2c_ptr + 8)
    pw21 = tl.load(prev_w2c_ptr + 9)
    pw22 = tl.load(prev_w2c_ptr + 10)
    pw23 = tl.load(prev_w2c_ptr + 11)

    # For hit pixels: transform best_prev_w into previous camera frame
    pcx_hit = pw00 * best_prev_wx + pw01 * best_prev_wy + pw02 * best_prev_wz + pw03
    pcy_hit = pw10 * best_prev_wx + pw11 * best_prev_wy + pw12 * best_prev_wz + pw13
    pcz_hit = pw20 * best_prev_wx + pw21 * best_prev_wy + pw22 * best_prev_wz + pw23

    # For sky pixels: rotate infinite direction vector into previous camera frame
    pcx_sky = pw00 * rdx + pw01 * rdy + pw02 * rdz
    pcy_sky = pw10 * rdx + pw11 * rdy + pw12 * rdz
    pcz_sky = pw20 * rdx + pw21 * rdy + pw22 * rdz

    pcx = tl.where(is_hit, pcx_hit, pcx_sky)
    pcy = tl.where(is_hit, pcy_hit, pcy_sky)
    pcz = tl.where(is_hit, pcz_hit, pcz_sky)

    valid_prev = pcz > 1e-4
    safe_pcz = tl.where(valid_prev, pcz, 1.0)
    u_prev = fx * (pcx / safe_pcz) + cx - 0.5
    v_prev = fy * (pcy / safe_pcz) + cy - 0.5
    mot_u = tl.where(valid_prev, u_prev - u_f, 0.0)
    mot_v = tl.where(valid_prev, v_prev - v_f, 0.0)

    # --- 4. Shadow / sky visibility ray toward sun_dir for C4 lighting coherence ---
    sky_vis = tl.where(is_hit, 1.0, 1.0)
    if HAS_STATIC:
        # Offset origin slightly along hit normal to prevent self-intersection
        sox = ox + best_t * rdx + best_nx * 0.02
        soy = oy + best_t * rdy + best_ny * 0.02
        soz = oz + best_t * rdz + best_nz * 0.02
        inv_sdx = 1.0 / (sun_dx if sun_dx != 0.0 else 1e-12)
        inv_sdy = 1.0 / (sun_dy if sun_dy != 0.0 else 1e-12)
        inv_sdz = 1.0 / (sun_dz if sun_dz != 0.0 else 1e-12)

        occluded = tl.zeros((TILE_H * TILE_W,), dtype=tl.int1)
        # Skip shadow test if surface faces strictly away from sun
        s_dot = best_nx * sun_dx + best_ny * sun_dy + best_nz * sun_dz
        s_node = tl.where(valid_flat & is_hit & (s_dot > 0.0), 0, -1)
        while tl.max(s_node, axis=0) >= 0:
            s_act = (s_node >= 0) & (~occluded)
            safe_sn = tl.where(s_act, s_node, 0)
            sn3 = safe_sn * 3

            bmin_x = tl.load(node_min_ptr + sn3 + 0)
            bmin_y = tl.load(node_min_ptr + sn3 + 1)
            bmin_z = tl.load(node_min_ptr + sn3 + 2)
            bmax_x = tl.load(node_max_ptr + sn3 + 0)
            bmax_y = tl.load(node_max_ptr + sn3 + 1)
            bmax_z = tl.load(node_max_ptr + sn3 + 2)

            tx0 = (bmin_x - sox) * inv_sdx
            tx1 = (bmax_x - sox) * inv_sdx
            ty0 = (bmin_y - soy) * inv_sdy
            ty1 = (bmax_y - soy) * inv_sdy
            tz0 = (bmin_z - soz) * inv_sdz
            tz1 = (bmax_z - soz) * inv_sdz

            tmin = tl.maximum(tl.maximum(tl.minimum(tx0, tx1), tl.minimum(ty0, ty1)), tl.minimum(tz0, tz1))
            tmax = tl.minimum(tl.minimum(tl.maximum(tx0, tx1), tl.maximum(ty0, ty1)), tl.maximum(tz0, tz1))
            s_box_hit = s_act & (tmax >= tl.maximum(tmin, 1e-3))

            t_cnt = tl.load(tri_count_ptr + safe_sn)
            t_start = tl.load(tri_start_ptr + safe_sn)
            s_leaf_hit = s_box_hit & (t_cnt > 0)
            max_sc = tl.max(tl.where(s_leaf_hit, t_cnt, 0), axis=0)
            sk = 0
            while sk < max_sc:
                stest = s_leaf_hit & (sk < t_cnt) & (~occluded)
                tid = tl.where(stest, t_start + sk, 0)
                t3 = tid * 3
                v0x = tl.load(s_v0_ptr + t3 + 0)
                v0y = tl.load(s_v0_ptr + t3 + 1)
                v0z = tl.load(s_v0_ptr + t3 + 2)
                e1x = tl.load(s_e1_ptr + t3 + 0)
                e1y = tl.load(s_e1_ptr + t3 + 1)
                e1z = tl.load(s_e1_ptr + t3 + 2)
                e2x = tl.load(s_e2_ptr + t3 + 0)
                e2y = tl.load(s_e2_ptr + t3 + 1)
                e2z = tl.load(s_e2_ptr + t3 + 2)

                px_v = sun_dy * e2z - sun_dz * e2y
                py_v = sun_dz * e2x - sun_dx * e2z
                pz_v = sun_dx * e2y - sun_dy * e2x
                det = e1x * px_v + e1y * py_v + e1z * pz_v
                safe_det = tl.where(tl.abs(det) < 1e-9, 1.0, det)
                inv_det = 1.0 / safe_det
                tvx = sox - v0x
                tvy = soy - v0y
                tvz = soz - v0z
                bu = (tvx * px_v + tvy * py_v + tvz * pz_v) * inv_det
                qvx = tvy * e1z - tvz * e1y
                qvy = tvz * e1x - tvx * e1z
                qvz = tvx * e1y - tvy * e1x
                bv = (sun_dx * qvx + sun_dy * qvy + sun_dz * qvz) * inv_det
                tt = (e2x * qvx + e2y * qvy + e2z * qvz) * inv_det

                sh = (
                    stest
                    & (tl.abs(det) >= 1e-9)
                    & (bu >= -1e-5)
                    & (bv >= -1e-5)
                    & ((bu + bv) <= 1.0 + 1e-5)
                    & (tt > 1e-3)
                )
                occluded = occluded | sh
                sk += 1

            hn = tl.load(hit_next_ptr + safe_sn)
            mn = tl.load(miss_next_ptr + safe_sn)
            s_node = tl.where(s_act & (~occluded), tl.where(s_box_hit, hn, mn), -1)

        # Also check dynamic doors/agents for shadow occlusion (so closing a door blocks light!)
        for d_idx in range(N_DYN):
            d3 = d_idx * 3
            dbmin_x = tl.load(dyn_aabb_min_ptr + d3 + 0)
            dbmin_y = tl.load(dyn_aabb_min_ptr + d3 + 1)
            dbmin_z = tl.load(dyn_aabb_min_ptr + d3 + 2)
            dbmax_x = tl.load(dyn_aabb_max_ptr + d3 + 0)
            dbmax_y = tl.load(dyn_aabb_max_ptr + d3 + 1)
            dbmax_z = tl.load(dyn_aabb_max_ptr + d3 + 2)

            tx0 = (dbmin_x - sox) * inv_sdx
            tx1 = (dbmax_x - sox) * inv_sdx
            ty0 = (dbmin_y - soy) * inv_sdy
            ty1 = (dbmax_y - soy) * inv_sdy
            tz0 = (dbmin_z - soz) * inv_sdz
            tz1 = (dbmax_z - soz) * inv_sdz
            tmin = tl.maximum(tl.maximum(tl.minimum(tx0, tx1), tl.minimum(ty0, ty1)), tl.minimum(tz0, tz1))
            tmax = tl.minimum(tl.minimum(tl.maximum(tx0, tx1), tl.maximum(ty0, ty1)), tl.maximum(tz0, tz1))
            sd_hit = valid_flat & is_hit & (s_dot > 0.0) & (~occluded) & (tmax >= tl.maximum(tmin, 1e-3))
            if tl.max(sd_hit.to(tl.int32), axis=0) > 0:
                base16 = d_idx * 16
                w00 = tl.load(dyn_w2l_ptr + base16 + 0)
                w01 = tl.load(dyn_w2l_ptr + base16 + 1)
                w02 = tl.load(dyn_w2l_ptr + base16 + 2)
                w03 = tl.load(dyn_w2l_ptr + base16 + 3)
                w10 = tl.load(dyn_w2l_ptr + base16 + 4)
                w11 = tl.load(dyn_w2l_ptr + base16 + 5)
                w12 = tl.load(dyn_w2l_ptr + base16 + 6)
                w13 = tl.load(dyn_w2l_ptr + base16 + 7)
                w20 = tl.load(dyn_w2l_ptr + base16 + 8)
                w21 = tl.load(dyn_w2l_ptr + base16 + 9)
                w22 = tl.load(dyn_w2l_ptr + base16 + 10)
                w23 = tl.load(dyn_w2l_ptr + base16 + 11)

                slox = w00 * sox + w01 * soy + w02 * soz + w03
                sloy = w10 * sox + w11 * soy + w12 * soz + w13
                sloz = w20 * sox + w21 * soy + w22 * soz + w23
                sldx = w00 * sun_dx + w01 * sun_dy + w02 * sun_dz
                sldy = w10 * sun_dx + w11 * sun_dy + w12 * sun_dz
                sldz = w20 * sun_dx + w21 * sun_dy + w22 * sun_dz

                dt_start = tl.load(dyn_tri_start_ptr + d_idx)
                dt_cnt = tl.load(dyn_tri_count_ptr + d_idx)
                sdk = 0
                while sdk < dt_cnt:
                    tid = dt_start + sdk
                    t3 = tid * 3
                    v0x = tl.load(d_v0_ptr + t3 + 0)
                    v0y = tl.load(d_v0_ptr + t3 + 1)
                    v0z = tl.load(d_v0_ptr + t3 + 2)
                    e1x = tl.load(d_e1_ptr + t3 + 0)
                    e1y = tl.load(d_e1_ptr + t3 + 1)
                    e1z = tl.load(d_e1_ptr + t3 + 2)
                    e2x = tl.load(d_e2_ptr + t3 + 0)
                    e2y = tl.load(d_e2_ptr + t3 + 1)
                    e2z = tl.load(d_e2_ptr + t3 + 2)

                    px_v = sldy * e2z - sldz * e2y
                    py_v = sldz * e2x - sldx * e2z
                    pz_v = sldx * e2y - sldy * e2x
                    det = e1x * px_v + e1y * py_v + e1z * pz_v
                    safe_det = tl.where(tl.abs(det) < 1e-9, 1.0, det)
                    inv_det = 1.0 / safe_det
                    tvx = slox - v0x
                    tvy = sloy - v0y
                    tvz = sloz - v0z
                    bu = (tvx * px_v + tvy * py_v + tvz * pz_v) * inv_det
                    qvx = tvy * e1z - tvz * e1y
                    qvy = tvz * e1x - tvx * e1z
                    qvz = tvx * e1y - tvy * e1x
                    bv = (sldx * qvx + sldy * qvy + sldz * qvz) * inv_det
                    tt = (e2x * qvx + e2y * qvy + e2z * qvz) * inv_det

                    sh = (
                        sd_hit
                        & (~occluded)
                        & (tl.abs(det) >= 1e-9)
                        & (bu >= -1e-5)
                        & (bv >= -1e-5)
                        & ((bu + bv) <= 1.0 + 1e-5)
                        & (tt > 1e-3)
                    )
                    occluded = occluded | sh
                    sdk += 1

        sky_vis = tl.where(is_hit, tl.where(occluded | (s_dot <= 0.0), 0.0, 1.0), 1.0)

    # --- 5. Store outputs ---
    final_depth = tl.where(is_hit, best_t, float("inf"))
    tl.store(out_depth_ptr + pix_idx, final_depth, mask=valid_flat)
    tl.store(out_normal_ptr + pix_idx * 3 + 0, best_nx, mask=valid_flat)
    tl.store(out_normal_ptr + pix_idx * 3 + 1, best_ny, mask=valid_flat)
    tl.store(out_normal_ptr + pix_idx * 3 + 2, best_nz, mask=valid_flat)
    tl.store(out_inst_ptr + pix_idx, best_inst, mask=valid_flat)
    tl.store(out_cls_ptr + pix_idx, best_cls.to(tl.uint8), mask=valid_flat)
    tl.store(out_surf_ptr + pix_idx, best_surf, mask=valid_flat)
    tl.store(out_uv_ptr + pix_idx * 2 + 0, best_u, mask=valid_flat)
    tl.store(out_uv_ptr + pix_idx * 2 + 1, best_v, mask=valid_flat)
    tl.store(out_motion_ptr + pix_idx * 2 + 0, mot_u, mask=valid_flat)
    tl.store(out_motion_ptr + pix_idx * 2 + 1, mot_v, mask=valid_flat)
    tl.store(out_sky_vis_ptr + pix_idx, sky_vis, mask=valid_flat)


class TritonRasterizer:
    """GPU 2-level raycaster maintaining static BVH + per-frame dynamic TLAS on CUDA."""

    def __init__(self, record: WorldRecord, device: str = "cuda") -> None:
        self.device = torch.device(device)
        self.record = record
        self._bvh: RopedBVH = build_roped_bvh(record.static_mesh, max_leaf_tris=4)
        self._has_static = len(record.static_mesh) > 0

        # Upload static BVH to GPU
        self.node_min = torch.from_numpy(self._bvh.node_min).to(self.device).contiguous()
        self.node_max = torch.from_numpy(self._bvh.node_max).to(self.device).contiguous()
        self.hit_next = torch.from_numpy(self._bvh.hit_next).to(self.device).contiguous()
        self.miss_next = torch.from_numpy(self._bvh.miss_next).to(self.device).contiguous()
        self.tri_start = torch.from_numpy(self._bvh.tri_start).to(self.device).contiguous()
        self.tri_count = torch.from_numpy(self._bvh.tri_count).to(self.device).contiguous()

        self.s_v0 = torch.from_numpy(self._bvh.v0).to(self.device).contiguous()
        self.s_e1 = torch.from_numpy(self._bvh.e1).to(self.device).contiguous()
        self.s_e2 = torch.from_numpy(self._bvh.e2).to(self.device).contiguous()
        self.s_n = torch.from_numpy(self._bvh.normal).to(self.device).contiguous()
        self.s_uv0 = torch.from_numpy(self._bvh.uv0).to(self.device).contiguous()
        self.s_duv1 = torch.from_numpy(self._bvh.duv1).to(self.device).contiguous()
        self.s_duv2 = torch.from_numpy(self._bvh.duv2).to(self.device).contiguous()
        self.s_inst = torch.from_numpy(self._bvh.instance_id).to(self.device).contiguous()
        self.s_cls = torch.from_numpy(self._bvh.class_id).to(self.device).contiguous()
        self.s_surf = torch.from_numpy(self._bvh.surface_id).to(self.device).contiguous()

        # Upload dynamic local mesh to GPU
        dm = record.dynamic_mesh
        self.d_v0 = torch.from_numpy(dm.v0).to(self.device).contiguous()
        self.d_e1 = torch.from_numpy((dm.v1 - dm.v0).astype(np.float32)).to(self.device).contiguous()
        self.d_e2 = torch.from_numpy((dm.v2 - dm.v0).astype(np.float32)).to(self.device).contiguous()
        self.d_n = torch.from_numpy(dm.normal).to(self.device).contiguous()
        self.d_uv0 = torch.from_numpy(dm.uv0).to(self.device).contiguous()
        self.d_duv1 = torch.from_numpy((dm.uv1 - dm.uv0).astype(np.float32)).to(self.device).contiguous()
        self.d_duv2 = torch.from_numpy((dm.uv2 - dm.uv0).astype(np.float32)).to(self.device).contiguous()
        self.d_inst = torch.from_numpy(dm.instance_id).to(self.device).contiguous()
        self.d_cls = torch.from_numpy(dm.class_id).to(self.device).contiguous()
        self.d_surf = torch.from_numpy(dm.surface_id).to(self.device).contiguous()

        # Dynamic instance descriptors
        self.dyn_instances = [inst for inst in record.instances if inst.is_dynamic and inst.tri_count > 0]
        self.n_dyn = len(self.dyn_instances)
        self._dyn_local_corners = []
        for inst in self.dyn_instances:
            mn, mx = inst.aabb_local
            corners = np.array(
                [
                    [mn[0], mn[1], mn[2], 1.0],
                    [mx[0], mn[1], mn[2], 1.0],
                    [mn[0], mx[1], mn[2], 1.0],
                    [mx[0], mx[1], mn[2], 1.0],
                    [mn[0], mn[1], mx[2], 1.0],
                    [mx[0], mn[1], mx[2], 1.0],
                    [mn[0], mx[1], mx[2], 1.0],
                    [mx[0], mx[1], mx[2], 1.0],
                ],
                dtype=np.float32,
            )
            self._dyn_local_corners.append(corners)

        if self.n_dyn > 0:
            self.dyn_tri_start = torch.tensor(
                [inst.tri_start for inst in self.dyn_instances], dtype=torch.int32, device=self.device
            )
            self.dyn_tri_count = torch.tensor(
                [inst.tri_count for inst in self.dyn_instances], dtype=torch.int32, device=self.device
            )
        else:
            self.dyn_tri_start = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self.dyn_tri_count = torch.zeros((1,), dtype=torch.int32, device=self.device)

        self.dyn_aabb_min = torch.zeros((max(1, self.n_dyn), 3), dtype=torch.float32, device=self.device)
        self.dyn_aabb_max = torch.zeros((max(1, self.n_dyn), 3), dtype=torch.float32, device=self.device)
        self.dyn_w2l = torch.zeros((max(1, self.n_dyn), 16), dtype=torch.float32, device=self.device)
        self.dyn_l2w = torch.zeros((max(1, self.n_dyn), 16), dtype=torch.float32, device=self.device)
        self.dyn_prev_l2w = torch.zeros((max(1, self.n_dyn), 16), dtype=torch.float32, device=self.device)

        self.clay_palette = torch.from_numpy(_CLASS_CLAY_RGB).to(self.device)

    def _upload_dynamic_transforms(
        self,
        curr_transforms: dict[int, np.ndarray],
        prev_transforms: dict[int, np.ndarray],
    ) -> None:
        if self.n_dyn == 0:
            return
        aabb_min = np.zeros((self.n_dyn, 3), dtype=np.float32)
        aabb_max = np.zeros((self.n_dyn, 3), dtype=np.float32)
        w2l = np.zeros((self.n_dyn, 16), dtype=np.float32)
        l2w = np.zeros((self.n_dyn, 16), dtype=np.float32)
        prev_l2w = np.zeros((self.n_dyn, 16), dtype=np.float32)

        for i, inst in enumerate(self.dyn_instances):
            M = curr_transforms[inst.instance_id].astype(np.float32)
            Mp = prev_transforms.get(inst.instance_id, M).astype(np.float32)
            Minv = np.linalg.inv(M).astype(np.float32)
            world_c = (M @ self._dyn_local_corners[i].T).T[:, :3]
            aabb_min[i] = world_c.min(axis=0) - 1e-4
            aabb_max[i] = world_c.max(axis=0) + 1e-4
            l2w[i] = M.reshape(-1)
            w2l[i] = Minv.reshape(-1)
            prev_l2w[i] = Mp.reshape(-1)

        self.dyn_aabb_min.copy_(torch.from_numpy(aabb_min), non_blocking=True)
        self.dyn_aabb_max.copy_(torch.from_numpy(aabb_max), non_blocking=True)
        self.dyn_w2l.copy_(torch.from_numpy(w2l), non_blocking=True)
        self.dyn_l2w.copy_(torch.from_numpy(l2w), non_blocking=True)
        self.dyn_prev_l2w.copy_(torch.from_numpy(prev_l2w), non_blocking=True)

    def render(
        self,
        c2w: np.ndarray,
        prev_c2w: np.ndarray,
        K: np.ndarray,
        h: int,
        w: int,
        curr_dyn_transforms: dict[int, np.ndarray],
        prev_dyn_transforms: dict[int, np.ndarray],
    ) -> dict[str, torch.Tensor]:
        self._upload_dynamic_transforms(curr_dyn_transforms, prev_dyn_transforms)

        c2w_f = np.asarray(c2w, dtype=np.float32).reshape(4, 4)
        prev_w2c_f = np.linalg.inv(np.asarray(prev_c2w, dtype=np.float64)).astype(np.float32)
        c2w_t = torch.from_numpy(c2w_f.reshape(-1)).to(self.device).contiguous()
        prev_w2c_t = torch.from_numpy(prev_w2c_f.reshape(-1)).to(self.device).contiguous()

        K_f = np.asarray(K, dtype=np.float32).reshape(3, 3)
        fx = float(K_f[0, 0])
        fy = float(K_f[1, 1])
        cx = float(K_f[0, 2])
        cy = float(K_f[1, 2])

        sun = np.asarray(self.record.meta.sun_direction, dtype=np.float64)
        sun_norm = float(np.linalg.norm(sun))
        if sun_norm < 1e-6:
            sun = np.array([0.3, -0.4, 0.866], dtype=np.float64)
        else:
            sun = sun / sun_norm

        out_depth = torch.empty((h, w), dtype=torch.float32, device=self.device)
        out_normal = torch.empty((h, w, 3), dtype=torch.float32, device=self.device)
        out_inst = torch.empty((h, w), dtype=torch.int32, device=self.device)
        out_cls = torch.empty((h, w), dtype=torch.uint8, device=self.device)
        out_surf = torch.empty((h, w), dtype=torch.int32, device=self.device)
        out_uv = torch.empty((h, w, 2), dtype=torch.float32, device=self.device)
        out_motion = torch.empty((h, w, 2), dtype=torch.float32, device=self.device)
        out_sky_vis = torch.empty((h, w), dtype=torch.float32, device=self.device)

        TILE_H = 8
        TILE_W = 8
        grid = (triton.cdiv(w, TILE_W), triton.cdiv(h, TILE_H))

        _raycast_bundle_kernel[grid](
            out_depth,
            out_normal,
            out_inst,
            out_cls,
            out_surf,
            out_uv,
            out_motion,
            out_sky_vis,
            self.node_min,
            self.node_max,
            self.hit_next,
            self.miss_next,
            self.tri_start,
            self.tri_count,
            self.s_v0,
            self.s_e1,
            self.s_e2,
            self.s_n,
            self.s_uv0,
            self.s_duv1,
            self.s_duv2,
            self.s_inst,
            self.s_cls,
            self.s_surf,
            self.dyn_aabb_min,
            self.dyn_aabb_max,
            self.dyn_w2l,
            self.dyn_l2w,
            self.dyn_prev_l2w,
            self.dyn_tri_start,
            self.dyn_tri_count,
            self.d_v0,
            self.d_e1,
            self.d_e2,
            self.d_n,
            self.d_uv0,
            self.d_duv1,
            self.d_duv2,
            self.d_inst,
            self.d_cls,
            self.d_surf,
            c2w_t,
            prev_w2c_t,
            fx,
            fy,
            cx,
            cy,
            float(sun[0]),
            float(sun[1]),
            float(sun[2]),
            H=h,
            W=w,
            N_DYN=self.n_dyn,
            HAS_STATIC=self._has_static,
            TILE_H=TILE_H,
            TILE_W=TILE_W,
            num_warps=4,
        )

        return {
            "depth": out_depth,
            "normal": out_normal,
            "instance_id": out_inst,
            "class_id": out_cls,
            "surface_id": out_surf,
            "uv": out_uv,
            "motion": out_motion,
            "sky_vis": out_sky_vis,
        }


def render_proxy_rgb(bundle: dict[str, Any]) -> torch.Tensor:
    """Plain Lambert clay render (uint8 HxWx3 on same CUDA device as bundle) using scene lights + sky_vis.

    One flat colour per class, no text, clean directional + point light + hemisphere sky shading.
    """
    depth: torch.Tensor = bundle["depth"]
    normal: torch.Tensor = bundle["normal"]
    cls: torch.Tensor = bundle["class_id"]
    sky_vis: torch.Tensor = bundle.get("sky_vis", torch.ones_like(depth))
    device = depth.device
    h, w = depth.shape

    palette = torch.from_numpy(_CLASS_CLAY_RGB).to(device)
    cls_idx = cls.long().clamp(0, palette.shape[0] - 1)
    albedo = palette[cls_idx]  # (H, W, 3)

    meta = bundle.get("meta") or {}
    sun_dir_arr = np.asarray(meta.get("sun_direction", [0.3, -0.4, 0.866]), dtype=np.float32)
    sun_dir_arr = sun_dir_arr / max(float(np.linalg.norm(sun_dir_arr)), 1e-6)
    sun_dir = torch.tensor(sun_dir_arr, dtype=torch.float32, device=device)
    sun_rgb = torch.tensor(meta.get("sun_rgb", [0.92, 0.94, 0.98]), dtype=torch.float32, device=device)
    sun_int = float(meta.get("sun_intensity", 0.75))
    sky_rgb = torch.tensor(meta.get("ambient_sky_rgb", [0.58, 0.62, 0.67]), dtype=torch.float32, device=device)

    is_hit = torch.isfinite(depth)
    # Reconstruct world position from depth, c2w, K for exact point light attenuation
    c2w_t = torch.as_tensor(bundle["c2w"], dtype=torch.float32, device=device)
    K_t = torch.as_tensor(bundle["K"], dtype=torch.float32, device=device)
    fx, fy, cx, cy = K_t[0, 0], K_t[1, 1], K_t[0, 2], K_t[1, 2]

    ys = torch.arange(h, dtype=torch.float32, device=device)
    xs = torch.arange(w, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dcx = (xx + 0.5 - cx) / fx
    dcy = (yy + 0.5 - cy) / fy
    dcz = torch.ones_like(dcx)
    ray_c = torch.stack([dcx, dcy, dcz], dim=-1)  # (H, W, 3)
    R = c2w_t[:3, :3]
    cam_o = c2w_t[:3, 3]
    ray_w = ray_c @ R.T  # (H, W, 3)
    safe_d = torch.where(is_hit, depth, torch.zeros_like(depth))
    world_pos = cam_o[None, None, :] + ray_w * safe_d[:, :, None]

    # Hemisphere ambient + sun Lambertian term
    hemi = (0.5 + 0.5 * normal[:, :, 2]).clamp(0.0, 1.0)
    # Outdoor ambient modulated by sky_vis, plus modest interior bounce so indoor rooms are never pitch black
    ambient = sky_rgb[None, None, :] * (0.22 + 0.35 * sky_vis[:, :, None] * (0.4 + 0.6 * hemi[:, :, None]))
    n_dot_sun = (normal * sun_dir[None, None, :]).sum(dim=-1).clamp(0.0, 1.0)
    direct = sun_rgb[None, None, :] * (sun_int * n_dot_sun[:, :, None] * sky_vis[:, :, None])

    total_light = ambient + direct

    # Add analytical point/area lights from the world record (for interior rooms, shop lamps, street lamps)
    lights = bundle.get("lights") or []
    for lt in lights:
        kind = lt["kind"] if isinstance(lt, dict) else lt.kind
        if kind == "directional":
            continue
        lpos_v = lt["pos_or_dir"] if isinstance(lt, dict) else lt.pos_or_dir
        lcol_v = lt["color_rgb"] if isinstance(lt, dict) else lt.color_rgb
        lint = float(lt["intensity"] if isinstance(lt, dict) else lt.intensity)
        lrad = float(lt["radius"] if isinstance(lt, dict) else lt.radius)

        lpos = torch.tensor(lpos_v, dtype=torch.float32, device=device)
        lcol = torch.tensor(lcol_v, dtype=torch.float32, device=device)
        vec = lpos[None, None, :] - world_pos
        dist2 = (vec * vec).sum(dim=-1).clamp(min=0.09)
        dist = torch.sqrt(dist2)
        ldir = vec / dist[:, :, None]
        ndotl = (normal * ldir).sum(dim=-1).clamp(0.0, 1.0)
        # Smooth window falloff to 0 at radius so interior lights don't bleed through distant exterior walls
        falloff = (1.0 - (dist / max(lrad, 0.5)) ** 2).clamp(0.0, 1.0) ** 2
        atten = lint * falloff / (1.0 + 0.35 * dist2)
        total_light = total_light + lcol[None, None, :] * (ndotl * atten)[:, :, None]

    # Subtle emissive boost for light_fixture class (17)
    is_lamp = cls == 17
    lit = albedo * total_light
    lit = torch.where(is_lamp[:, :, None], (albedo * 1.15).clamp(0.0, 1.0), lit)

    # Clean sky gradient along world ray Z for background pixels
    ray_w_norm = ray_w / torch.linalg.norm(ray_w, dim=-1, keepdim=True).clamp(min=1e-6)
    sky_t = ray_w_norm[:, :, 2].clamp(0.0, 1.0)[:, :, None]
    horizon_rgb = (sky_rgb * 1.15).clamp(0.0, 1.0)[None, None, :]
    zenith_rgb = (sky_rgb * 0.72).clamp(0.0, 1.0)[None, None, :]
    sky_col = horizon_rgb * (1.0 - sky_t) + zenith_rgb * sky_t

    img = torch.where(is_hit[:, :, None], lit, sky_col)
    # Soft Reinhard tone-map + sRGB gamma approximation for clean dynamic range
    img = img / (1.0 + 0.35 * img)
    img = img.clamp(0.0, 1.0).pow(1.0 / 2.2)
    return (img * 255.0 + 0.5).to(torch.uint8).contiguous()
