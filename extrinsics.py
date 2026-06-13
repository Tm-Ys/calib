#!/usr/bin/env python3
"""
相机-LiDAR 外参联合标定 (camera_optical -> /rslidar, ==base_link)
输入: results/intrinsics.json (K,D,board) + test2/test2/{selected_images, pointclouds/rslidar_points}
输出: results/extrinsics.json
      results/viz/extrinsic_projection.png  (雷达点投影到图像的蒙太奇)
      results/viz/extrinsic_summary.png     (残差 + 外参数值)
依赖: pip install opencv-contrib-python numpy scipy matplotlib open3d

方法: 板子平面配准 (Plane-Pose Correspondence)
  - 相机侧 solvePnP 给出每帧板子在相机系的法向 n_cam 与中心 C_cam (可靠)
  - 雷达侧 自动提取板子平面 -> n_lid, C_lid (去地 + 距离先验 + DBSCAN + 平面/尺寸筛选)
  - 多帧联立: Kabsch 求旋转 R, 最小二乘求平移 t; 迭代重提取; 非线性精化 + RANSAC
"""

import cv2
import numpy as np
import json
import os
import glob
import re

import open3d as o3d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt

# ── 配置 ────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
INTR_JSON   = os.path.join(BASE_DIR, "results", "intrinsics.json")
IMG_DIR     = os.path.join(BASE_DIR, "test2", "test2", "selected_images")
LID_DIR     = os.path.join(BASE_DIR, "test2", "test2", "pointclouds", "rslidar_points")
DT_MAX      = 0.15            # 图像-雷达 header 时间戳最大容差 (s)
OUTPUT_DIR  = os.path.join(BASE_DIR, "results", "viz")
OUTPUT_JSON = os.path.join(BASE_DIR, "results", "extrinsics.json")

# 雷达板子提取参数 (可调)
GROUND_NZ    = 0.85           # |法向z|>此值视为水平面(地面/桌面)并移除
GROUND_ITERS = 4
DIST_PRIOR   = 0.40           # 首轮: 与相机测距 d_cam 的半径容差 (m)
PRED_RADIUS  = 0.55           # 预测板心周围取点半径 (m)
DBS_EPS      = 0.06
DBS_MIN      = 15
PLANE_DIST   = 0.015          # 平面拟合内点距离阈值 (m)
PLANAR_RATIO = 0.60           # 簇内平面内点率下限
EXT_LO, EXT_HI = (0.30, 0.75)  # 板子长边范围 (m)
EXT2_LO, EXT2_HI = (0.18, 0.55)  # 板子短边范围 (m)
CNT_LO, CNT_HI = 30, 800
# 求解参数
N_ITERS      = 4              # 提取-求解迭代轮数
RANSAC_C_M   = 0.10           # 中心残差内点阈值 (m)
RANSAC_N_DEG = 10.0           # 法向夹角内点阈值 (deg)
F_SCALE      = 0.03           # soft_l1 尺度 (m)
JOINT_INTR   = False          # True: 同时精化 fx,fy,cx,cy (真联合)
DEBUG        = False          # 打印每帧板子提取详情
# ───────────────────────────────────────────────────────


def hdr_ts(fn):
    m = re.search(r'_hdr_([0-9.]+)\.(?:png|pcd)$', os.path.basename(fn))
    return float(m.group(1))


def load_pcd_xyz(path):
    """读取 ascii PCD 前3列 x y z (米)"""
    pts, ind = [], False
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("DATA"):
                ind = True
                continue
            if ind and s:
                p = s.split()
                pts.append([float(p[0]), float(p[1]), float(p[2])])
    return np.asarray(pts, np.float64)


def load_pairs():
    imgs = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
    lids = sorted(glob.glob(os.path.join(LID_DIR, "*.pcd")))
    lt = np.array([hdr_ts(x) for x in lids])
    pairs = []
    for im in imgs:
        t = hdr_ts(im)
        j = int(np.argmin(np.abs(lt - t)))
        dt = lt[j] - t
        if abs(dt) <= DT_MAX:
            pairs.append((im, lids[j], dt))
    print(f"[配对] 保留 {len(pairs)} 帧 (|Δt|<={DT_MAX}s)")
    return pairs


def board_geometry(board, square_m):
    obj = np.zeros((board[0] * board[1], 3), np.float64)
    for i in range(board[1]):
        for j in range(board[0]):
            obj[i * board[0] + j] = [j * square_m, i * square_m, 0.0]
    center = np.array([(board[0] - 1) / 2 * square_m,
                       (board[1] - 1) / 2 * square_m, 0.0])
    return obj, center


def detect_camera(img_path, obj_m, center_obj, K, dist, board, crit):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(
        gray, board,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ret:
        return None
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
    ok, rvec, tvec = cv2.solvePnP(obj_m, corners, K, dist)
    if not ok:
        return None
    Rcw, _ = cv2.Rodrigues(rvec)
    C = Rcw @ center_obj + tvec.flatten()
    n = Rcw @ np.array([0.0, 0.0, 1.0])
    bx = Rcw @ np.array([1.0, 0.0, 0.0])       # 板子面内 x/y 轴 (相机系)
    by = Rcw @ np.array([0.0, 1.0, 0.0])
    if np.dot(n, C) > 0:                       # 法向统一朝传感器
        n = -n
    return dict(img=img, corners2d=corners.reshape(-1, 2),
                C_cam=C, n_cam=n, d_cam=float(np.linalg.norm(tvec)),
                bx_cam=bx, by_cam=by)


def remove_horizontal(pcd, nz_thresh=GROUND_NZ, iters=GROUND_ITERS):
    """迭代移除近水平平面(地面/桌面)"""
    cur = pcd
    for _ in range(iters):
        if len(cur.points) < 50:
            break
        model, inl = cur.segment_plane(PLANE_DIST, 3, 1000)
        if abs(model[2]) > nz_thresh:
            cur = cur.select_by_index(inl, invert=True)
        else:
            break
    return cur


def cluster_extents(inliers):
    """板面内点的两个主轴展宽 (长边, 短边), 用于板子尺寸判定"""
    if len(inliers) < 10:
        return 0.0, 0.0
    c = inliers.mean(axis=0)
    cov = np.cov((inliers - c).T)
    w, v = np.linalg.eigh(cov)                # 升序
    e1 = np.ptp(inliers @ v[:, 2])            # 最大方差方向展宽
    e2 = np.ptp(inliers @ v[:, 1])
    return float(max(e1, e2)), float(min(e1, e2))


def extract_lidar(pcd_path, d_cam, predict=None):
    """提取板子平面 -> (C_lid, n_lid, inliers_xyz) 或 None
    球域 -> 先 DBSCAN 聚类原始点 -> 每簇单独拟平面 + 板子尺寸过滤 -> 取离预测最近者
    (聚类优先, 避免墙主导单平面拟合)"""
    xyz = load_pcd_xyz(pcd_path)
    if len(xyz) < 50:
        return None
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd = remove_horizontal(pcd)

    pts = np.asarray(pcd.points)
    if predict is not None:
        m = np.linalg.norm(pts - predict, axis=1) < PRED_RADIUS
    else:
        r = np.linalg.norm(pts, axis=1)
        m = (np.abs(r - d_cam) < DIST_PRIOR) & (pts[:, 0] > -1.0)  # 前向 + 距离先验
    pts = pts[m]
    dbg = [f"ball={len(pts)}"]
    if len(pts) < 15:
        if DEBUG: print("    " + " ".join(dbg) + " -> too few")
        return None

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts)
    labels = np.array(pc.cluster_dbscan(eps=DBS_EPS, min_points=8))
    n_sig = len(set(labels.tolist()) - {-1})
    best = None
    cands = []
    for cid in set(labels.tolist()):
        if cid < 0:
            continue
        clu = pts[labels == cid]
        if len(clu) < 12:
            continue
        # 该簇单独拟平面
        pcc = o3d.geometry.PointCloud()
        pcc.points = o3d.utility.Vector3dVector(clu)
        model, inl = pcc.segment_plane(PLANE_DIST, 3, 1000)
        inl_xyz = clu[inl]
        if len(inl_xyz) < 12 or len(inl_xyz) / len(clu) < PLANAR_RATIO:
            continue
        e1, e2 = cluster_extents(inl_xyz)
        ok_size = (EXT_LO <= e1 <= EXT_HI and EXT2_LO <= e2 <= EXT2_HI
                   and e2 >= 0.18)                       # 拒绝细长条(墙边)
        cands.append((len(inl_xyz), e1, e2, ok_size))
        if not ok_size:
            continue
        cent = inl_xyz.mean(axis=0)
        score = (np.linalg.norm(cent - predict) if predict is not None
                 else abs(np.linalg.norm(cent) - d_cam))
        if best is None or score < best[0]:
            n = np.array(model[:3], np.float64)
            n /= np.linalg.norm(n)
            if np.dot(n, cent) > 0:
                n = -n                       # 朝传感器
            best = (score, cent, n, inl_xyz)
    if DEBUG:
        cerr = (f"{np.linalg.norm(best[1]-predict):.2f}" if best else "-")
        cstr = " | ".join(f"n={n},e=({e1:.2f},{e2:.2f}),{'ok' if o else 'x'}"
                          for n, e1, e2, o in cands[:4])
        print("    " + " ".join(dbg) + f" clusters={n_sig} [{cstr}] -> cerr={cerr}")
    if best is None:
        return None
    _, C_lid, n_lid, inl = best
    return C_lid, n_lid, inl


def extract_board_rect(pcd_path, C_pred, n_pred, bx, by,
                       half=(0.33, 0.23), plane_tol=0.05):
    """矩形引导提取: 相机把板子精确矩形投到雷达系, 只取落在预测板平面+矩形内的点
    (从墙/杂乱场景里精准切出板子, 解决几何消歧)"""
    xyz = load_pcd_xyz(pcd_path)
    if len(xyz) < 50:
        return None
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd = remove_horizontal(pcd)
    pts = np.asarray(pcd.points)
    d = n_pred @ C_pred
    on_plane = np.abs(pts @ n_pred - d) < plane_tol
    rel = pts - C_pred
    inside = on_plane & (np.abs(rel @ bx) < half[0]) & (np.abs(rel @ by) < half[1])
    inl = pts[inside]
    if len(inl) < 12:
        return None
    pcc = o3d.geometry.PointCloud()
    pcc.points = o3d.utility.Vector3dVector(inl)
    model, m = pcc.segment_plane(0.012, 3, 500)
    inl2 = inl[m]
    if len(inl2) < 10:
        return None
    n_lid = np.array(model[:3], np.float64)
    n_lid /= np.linalg.norm(n_lid)
    C_lid = inl2.mean(axis=0)
    if np.dot(n_lid, C_lid) > 0:
        n_lid = -n_lid
    return C_lid, n_lid, inl2


def solve_robust(cam, lid, ncam, nlid, rho_cam, rho_lid,
                 n_trials=600, ang_thr=15.0, c_thr=0.25, d_thr=0.12, w_c=0.5):
    """RANSAC: 抽3帧 -> Kabsch求R -> 组合求t -> 按法向+质心+偏置残差计共识"""
    N = len(ncam)
    cam = np.asarray(cam); lid = np.asarray(lid)

    def t_from(R, idx):
        """对子集 idx 组合求 t (平面偏置 + 质心)"""
        M = len(idx)
        A_p = ncam[idx] @ R.T
        b_p = rho_lid[idx] - rho_cam[idx]
        A_c = np.repeat(np.eye(3), M, axis=0)
        b_c = (lid[idx] - cam[idx] @ R.T).reshape(-1)
        A = np.vstack([A_p, w_c * A_c]); b = np.concatenate([b_p, w_c * b_c])
        return np.linalg.lstsq(A, b, rcond=None)[0]

    def consensus(R, t):
        ang = np.degrees(np.arccos(np.clip(
            np.einsum('ij,ij->i', nlid, ncam @ R.T), -1, 1)))
        cres = np.linalg.norm(lid - (cam @ R.T + t), axis=1)
        dres = np.abs(rho_lid - rho_cam - (ncam @ R.T) @ t)
        return np.where((ang < ang_thr) & (cres < c_thr) & (dres < d_thr))[0]

    best_n, best_inl = -1, np.arange(min(3, N))
    for _ in range(n_trials):
        idx = np.random.choice(N, 3, replace=False)
        Rc = kabsch(ncam[idx], nlid[idx])
        tc = t_from(Rc, idx)
        inl = consensus(Rc, tc)
        if len(inl) > best_n:
            best_n, best_inl = len(inl), inl
    inl = best_inl
    R = kabsch(ncam[inl], nlid[inl])
    t = t_from(R, inl)
    return R, t, inl.tolist()


def kabsch(a, b):
    """求 R 使 b ≈ R a (a,b: N×3), 最小化 Σ‖b - R a‖²"""
    H = a.T @ b
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R


def residuals(params, frames, joint):
    if joint:
        rot = params[:3]; t = params[3:6]; kp = params[6:10]
        R = Rotation.from_rotvec(rot).as_matrix()
        fx, fy, cx, cy = kp
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    else:
        R = Rotation.from_rotvec(params[:3]).as_matrix()
        t = params[3:6]
    res = []
    for f in frames:
        res.append(f['n_lid'] - R @ f['n_cam'])          # 法向 (3)
        rho_res = f['rho_lid'] - f['rho_cam'] - (R @ f['n_cam']) @ t  # 平面偏置 (1, 无偏)
        res.append(np.array([rho_res]))
        res.append(0.5 * (f['C_lid'] - (R @ f['C_cam'] + t)))   # 质心 (3, 加权, 补面内)
    return np.concatenate(res)


def refine(frames, R0, t0, K0, joint):
    p0 = np.concatenate([Rotation.from_matrix(R0).as_rotvec(), t0])
    if joint:
        p0 = np.concatenate([p0, [K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2]]])
    inl_idx = list(range(len(frames)))
    R, t, K = R0.copy(), t0.copy(), K0.copy()
    for _ in range(4):
        sub = [frames[i] for i in inl_idx]
        sol = least_squares(residuals, p0, args=(sub, joint),
                            loss='soft_l1', f_scale=F_SCALE, max_nfev=2000)
        p0 = sol.x
        if joint:
            R = Rotation.from_rotvec(sol.x[:3]).as_matrix()
            t = sol.x[3:6]
            fx, fy, cx, cy = sol.x[6:10]
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        else:
            R = Rotation.from_rotvec(sol.x[:3]).as_matrix()
            t = sol.x[3:6]
        # RANSAC 内点筛选: 法向夹角 + 平面偏置残差
        keep = []
        for i in inl_idx:
            f = frames[i]
            ang = np.degrees(np.arccos(np.clip(
                np.dot(f['n_lid'], R @ f['n_cam']), -1, 1)))
            rho_res = abs(f['rho_lid'] - f['rho_cam'] - (R @ f['n_cam']) @ t)
            if ang < RANSAC_N_DEG and rho_res < RANSAC_C_M:
                keep.append(i)
        if len(keep) == len(inl_idx) or len(keep) < 6:
            inl_idx = keep if len(keep) >= 6 else inl_idx
            break
        inl_idx = keep
    return R, t, K, inl_idx


def project_lidar_to_img(pts_lid, R, t, K, dist):
    """雷达点 -> 相机系 -> 像素. 返回 (uv, valid, depth)"""
    Rt = R.T
    p_cam = (pts_lid - t) @ Rt.T
    front = p_cam[:, 2] > 0.5
    uv = np.full((len(pts_lid), 2), -1.0)
    depth = np.linalg.norm(p_cam, axis=1)
    if front.any():
        proj, _ = cv2.projectPoints(p_cam[front].astype(np.float32),
                                    np.zeros(3), np.zeros(3), K, dist)
        uv[front] = proj.reshape(-1, 2)
    return uv, front, depth


def save_json(R, t, q, euler, frames, inl_idx, K, cov):
    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    ang = [np.degrees(np.arccos(np.clip(
            np.dot(f['n_lid'], R @ f['n_cam']), -1, 1))) for f in frames]
    cer = [1000 * abs(f['rho_lid'] - f['rho_cam'] - (R @ f['n_cam']) @ t)
           for f in frames]
    inl = set(inl_idx)
    res = {
        "frame_from": "camera_optical",
        "frame_to": "rslidar (=base_link)",
        "R": R.tolist(),
        "quaternion_xyzw": q.tolist(),
        "t_meters": t.tolist(),
        "euler_xyz_deg": euler.tolist(),
        "intrinsics_used": "refined" if JOINT_INTR else "fixed",
        "K": K.tolist(),
        "n_frames_total": len(frames),
        "n_frames_inlier": len(inl_idx),
        "residual_normal_deg": float(np.mean([ang[i] for i in inl_idx])),
        "residual_plane_mm": float(np.mean([cer[i] for i in inl_idx])),
        "projection_coverage_pct": float(cov),
        "per_frame": [
            {"idx": i, "inlier": i in inl,
             "normal_err_deg": float(ang[i]),
             "plane_err_mm": float(cer[i])} for i in range(len(frames))
        ],
    }
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(res, f, indent=2)
    print(f"[保存] {OUTPUT_JSON}")


def save_projection_montage(frames, R, t, K, dist):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pick = frames[::max(1, len(frames) // 9)][:9]
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    for ax, f in zip(axes.ravel(), pick):
        img = f['img'].copy()
        xyz = load_pcd_xyz(f['pcd'])
        # 只投前向、5m 内点, 按深度上色
        m = (xyz[:, 0] > -1) & (np.linalg.norm(xyz, axis=1) < 6.0)
        uv, front, depth = project_lidar_to_img(xyz[m], R, t, K, dist)
        ok = front & (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & \
             (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
        if ok.any():
            d = depth[ok]; dn = np.clip((d - 0.5) / 5.0, 0, 1)
            cmap = plt.cm.jet(dn)[..., :3] * 255
            for (u, v), c in zip(uv[ok].astype(int), cmap.astype(int)):
                if 0 <= v < img.shape[0] and 0 <= u < img.shape[1]:
                    img[v, u] = c
        # 板子点高亮 (亮青) 叠加
        buv, bfront, _ = project_lidar_to_img(f['inl_lid'], R, t, K, dist)
        bok = bfront & (buv[:, 0] >= 0) & (buv[:, 0] < img.shape[1]) & \
              (buv[:, 1] >= 0) & (buv[:, 1] < img.shape[0])
        for u, v in buv[bok].astype(int):
            cv2.circle(img, (u, v), 1, (255, 255, 255), -1)
        # 板子多边形
        hull = cv2.convexHull(f['corners2d'].astype(np.float32))
        cv2.polylines(img, [hull.astype(int)], True, (0, 255, 255), 2)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(os.path.basename(f['img_path'])[:18], fontsize=8)
        ax.axis('off')
    for ax in axes.ravel()[len(pick):]:
        ax.axis('off')
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "extrinsic_projection.png")
    plt.savefig(out, dpi=110, bbox_inches='tight')
    plt.close()
    print(f"[可视化] {out}")


def save_summary(frames, R, t, inl_idx, ang, cer, cov):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 5),
                                 gridspec_kw={'width_ratios': [1.4, 1]})
    inl = set(inl_idx)
    cols = ['g' if i in inl else 'r' for i in range(len(frames))]
    x = np.arange(len(frames))
    a1.bar(x, cer, color=cols)
    a1.axhline(np.mean([cer[i] for i in inl_idx]), color='k', ls='--',
               label=f"inlier mean={np.mean([cer[i] for i in inl_idx]):.1f}mm")
    a1.set_xlabel("frame"); a1.set_ylabel("plane-offset err (mm)")
    a1.set_title("Per-frame plane residual (green=inlier)")
    a1.legend()
    q = Rotation.from_matrix(R).as_quat()
    txt = (f"R =\n{np.array2string(R, precision=4)}\n\n"
           f"t (m) = [{t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}]\n"
           f"quat xyzw = [{', '.join(f'{v:.4f}' for v in q)}]\n"
           f"inliers = {len(inl_idx)}/{len(frames)}\n"
           f"normal err = {np.mean([ang[i] for i in inl_idx]):.2f}°\n"
           f"plane err = {np.mean([cer[i] for i in inl_idx]):.2f} mm\n"
           f"proj coverage = {cov:.1f}%")
    a2.axis('off')
    a2.text(0.02, 0.98, txt, transform=a2.transAxes, va='top',
            ha='left', family='monospace', fontsize=10)
    a2.set_title("Extrinsic: camera_optical -> rslidar")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "extrinsic_summary.png")
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[可视化] {out}")


def coverage_score(frames, R, t, K, dist):
    """内点帧中雷达板子点投影落入[物理板面]的平均比例.
    物理板面 = 内角点凸包放大1.25倍 (激光打到含白边的板面, 比内角大)"""
    covs = []
    for f in frames:
        uv, front, _ = project_lidar_to_img(f['inl_lid'], R, t, K, dist)
        ok = front & (uv[:, 0] >= 0)
        if ok.sum() < 5:
            continue
        hull = cv2.convexHull(f['corners2d'].astype(np.float32))
        c = hull.mean(axis=0).squeeze()
        hull_exp = (c + (hull.squeeze() - c) * 1.25).reshape(-1, 1, 2)
        inside = sum(cv2.pointPolygonTest(hull_exp, (float(u), float(v)), False) >= 0
                     for u, v in uv[ok])
        covs.append(100.0 * inside / ok.sum())
    return float(np.mean(covs)) if covs else 0.0


def main():
    np.random.seed(0)
    with open(INTR_JSON) as f:
        I = json.load(f)
    board = tuple(I["board_size"]); square = I["square_mm"] / 1000.0
    K0 = np.array(I["K"], np.float64); dist = np.array(I["D"], np.float64)
    obj_m, center_obj = board_geometry(board, square)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    print(f"[内参] fx={K0[0,0]:.1f} fy={K0[1,1]:.1f} 板={board} 方格={square*1000:.0f}mm")

    pairs = load_pairs()
    frames = []
    for im, pcd, dt in pairs:
        c = detect_camera(im, obj_m, center_obj, K0, dist, board, crit)
        if c is None:
            continue
        c['pcd'] = pcd; c['img_path'] = im; c['dt'] = dt
        frames.append(c)
    print(f"[相机侧] solvePnP 成功 {len(frames)} 帧")

    # 初始外参: 相机光学系 (z前/x右/y下) -> 雷达系 (x前/y左/z上) 的约定旋转 + 小偏移
    R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    t = np.array([0.0, 0.0, 0.3])
    for f in frames:
        f['rho_cam'] = float(np.dot(f['n_cam'], f['C_cam']))

    # 单次提取: 用 R0,t0 先验预测板心, 大球域内提取板子 (不迭代, 避免发散)
    n_found = 0
    for f in frames:
        pred = R @ f['C_cam'] + t
        r = extract_lidar(f['pcd'], f['d_cam'], predict=pred)
        if r is not None:
            C_lid, n_lid, inl = r
            f.update(C_lid=C_lid, n_lid=n_lid, inl_lid=inl,
                     rho_lid=float(np.dot(n_lid, C_lid)))
            n_found += 1
        else:
            f.update(C_lid=None, n_lid=None, inl_lid=None, rho_lid=None)
    print(f"[雷达侧] 提取到板子 {n_found}/{len(frames)} 帧")
    valid = [f for f in frames if f['C_lid'] is not None]
    if len(valid) < 6:
        raise RuntimeError(f"有效帧过少 ({len(valid)}), 需放宽雷达筛选阈值")

    cam = np.array([f['C_cam'] for f in valid])
    lid = np.array([f['C_lid'] for f in valid])
    ncam = np.array([f['n_cam'] for f in valid])
    nlid = np.array([f['n_lid'] for f in valid])
    rho_cam = np.array([f['rho_cam'] for f in valid])
    rho_lid = np.array([f['rho_lid'] for f in valid])
    R, t, inl = solve_robust(cam, lid, ncam, nlid, rho_cam, rho_lid)
    print(f"[粗求解] 内点 {len(inl)}/{len(valid)} 帧")

    # 矩形引导精化: 用当前 (R,t) 把板子精确矩形投到雷达系, 精准切出板子 -> 重解, 收敛
    for it in range(6):
        n_found = 0
        for f in frames:
            C_pred = R @ f['C_cam'] + t
            n_pred = R @ f['n_cam']; n_pred /= np.linalg.norm(n_pred)
            bx = R @ f['bx_cam']; by = R @ f['by_cam']
            r = extract_board_rect(f['pcd'], C_pred, n_pred, bx, by)
            if r is not None:
                C_lid, n_lid, inl_pts = r
                f.update(C_lid=C_lid, n_lid=n_lid, inl_lid=inl_pts,
                         rho_lid=float(np.dot(n_lid, C_lid)))
                n_found += 1
            else:
                f.update(C_lid=None, n_lid=None, inl_lid=None, rho_lid=None)
        valid = [f for f in frames if f['C_lid'] is not None]
        if len(valid) < 6:
            break
        cam = np.array([f['C_cam'] for f in valid])
        lid = np.array([f['C_lid'] for f in valid])
        ncam = np.array([f['n_cam'] for f in valid])
        nlid = np.array([f['n_lid'] for f in valid])
        rho_cam = np.array([f['rho_cam'] for f in valid])
        rho_lid = np.array([f['rho_lid'] for f in valid])
        Rn, tn, inl2 = solve_robust(cam, lid, ncam, nlid, rho_cam, rho_lid)
        dR = np.linalg.norm(Rn - R); dt = np.linalg.norm(tn - t)
        R, t = Rn, tn
        print(f"[精化 {it}] 板子 {n_found}/{len(frames)} 内点 {len(inl2)}/{len(valid)}  "
              f"ΔR={dR:.4f} Δt={dt:.4f}m")
        if dR < 1e-3 and dt < 1e-3:
            break

    # 非线性精化 + RANSAC
    valid_frames = [f for f in frames if f['C_lid'] is not None]
    R, t, K, inl_idx = refine(valid_frames, R, t, K0, JOINT_INTR)
    print(f"[精化] 内点 {len(inl_idx)}/{len(valid_frames)} 帧")

    # 指标 + 可视化 (平面偏置残差为主指标, 无偏)
    ang = [np.degrees(np.arccos(np.clip(
           np.dot(f['n_lid'], R @ f['n_cam']), -1, 1))) for f in valid_frames]
    cer = [1000 * abs(f['rho_lid'] - f['rho_cam'] - (R @ f['n_cam']) @ t)
           for f in valid_frames]
    cov = coverage_score(valid_frames, R, t, K, dist)

    q = Rotation.from_matrix(R).as_quat()
    euler = Rotation.from_matrix(R).as_euler('XYZ', degrees=True)
    save_json(R, t, q, euler, valid_frames, inl_idx, K, cov)
    save_summary(valid_frames, R, t, inl_idx, ang, cer, cov)
    save_projection_montage(valid_frames, R, t, K, dist)

    print("\n=== 外参结果 camera_optical -> rslidar ===")
    print(f"R =\n{np.array2string(R, precision=4)}")
    print(f"t (m) = [{t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}]")
    print(f"quat xyzw = [{', '.join(f'{v:.4f}' for v in q)}]")
    print(f"内点 {len(inl_idx)}/{len(valid_frames)}  "
          f"法向误差 {np.mean([ang[i] for i in inl_idx]):.2f}°  "
          f"平面偏置误差 {np.mean([cer[i] for i in inl_idx]):.2f}mm  "
          f"投影覆盖 {cov:.1f}%")


if __name__ == "__main__":
    main()
