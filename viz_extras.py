#!/usr/bin/env python3
"""
额外可视化 (复用 extrinsics.py 的函数与已标定结果):
  1) 3D 点云叠加: 雷达点云 + 相机视锥 + 板子 (matplotlib 静态; 可选 open3d 交互)
  2) 单帧高分辨率投影: 每个内点帧单独一张全分辨率 PNG
  3) 位姿一致性散点: 残差散点 + 标定位姿空间分布
用法:
  python viz_extras.py                # 生成全部 3 张/组静态图
  python viz_extras.py --interactive  # 额外弹出 open3d 交互窗口 (可旋转)
"""
import os
import sys
import json
import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import open3d as o3d

import extrinsics as E

# 中文字体 (Windows)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE = E.BASE_DIR
INTR = os.path.join(BASE, "results", "intrinsics.json")
EXT  = os.path.join(BASE, "results", "extrinsics.json")
OUT  = os.path.join(BASE, "results", "viz")


def load_setup():
    I = json.load(open(INTR))
    X = json.load(open(EXT))
    board = tuple(I["board_size"]); sq = I["square_mm"] / 1000.0
    K = np.array(I["K"]); dist = np.array(I["D"])
    R = np.array(X["R"]); t = np.array(X["t_meters"])
    obj, center = E.board_geometry(board, sq)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    return dict(board=board, sq=sq, K=K, dist=dist, R=R, t=t,
                obj=obj, center=center, crit=crit, per_frame=X["per_frame"])


def build_frames(S):
    """重建每帧: solvePnP (相机侧) + 用已解 R,t 矩形引导提取板子 (雷达侧)"""
    pairs = E.load_pairs()
    frames = []
    for im, pcd, dt in pairs:
        c = E.detect_camera(im, S["obj"], S["center"], S["K"], S["dist"],
                            S["board"], S["crit"])
        if c is None:
            continue
        c["pcd"] = pcd; c["img_path"] = im
        Cpred = S["R"] @ c["C_cam"] + S["t"]
        npr = S["R"] @ c["n_cam"]; npr /= np.linalg.norm(npr)
        bx = S["R"] @ c["bx_cam"]; by = S["R"] @ c["by_cam"]
        r = E.extract_board_rect(pcd, Cpred, npr, bx, by)
        if r is not None:
            c["C_lid"], c["n_lid"], c["inl_lid"] = r
        else:
            c["C_lid"] = c["n_lid"] = c["inl_lid"] = None
        frames.append(c)
    return frames


# ── 1) 3D 点云叠加 ─────────────────────────────────────
def viz_3d(frames, S):
    valid = [f for f in frames if f["C_lid"] is not None]
    pick = valid[::max(1, len(valid) // 2)][:2]
    for fi, f in enumerate(pick):
        xyz = E.load_pcd_xyz(f["pcd"])[::6]                 # 降采样提速
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=0.4, c=xyz[:, 2],
                   cmap="viridis", alpha=0.45, label="lidar")
        b = f["inl_lid"]
        ax.scatter(b[:, 0], b[:, 1], b[:, 2], s=6, c="red", label="board")
        # 相机视锥: 原点 t, 三个光学轴 (R 的列) 映射到雷达系
        O = S["t"]
        for col, name, c2 in zip(range(3), ["x(right)", "y(down)", "z(fwd)"],
                                 ["magenta", "cyan", "blue"]):
            v = S["R"][:, col] * 0.6
            ax.quiver(O[0], O[1], O[2], v[0], v[1], v[2], color=c2, lw=2)
        ax.scatter([O[0]], [O[1]], [O[2]], c="blue", s=50, marker="o",
                   label="camera")
        ax.scatter([0], [0], [0], c="black", s=50, marker="^",
                   label="lidar origin")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
        ax.set_title(f"3D 场景 frame {fi}  (相机视锥 + 板子 + 雷达点云)")
        ax.legend(loc="upper right", fontsize=8)
        lo = np.vstack([xyz, b, O]).min(0) - 0.3
        hi = np.vstack([xyz, b, O]).max(0) + 0.3
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        try:
            ax.set_box_aspect((hi - lo))
        except Exception:
            pass
        out = os.path.join(OUT, f"cloud3d_frame{fi}.png")
        plt.savefig(out, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"[3D] {out}")


def launch_open3d(frames, S, idx=0):
    valid = [f for f in frames if f["C_lid"] is not None]
    f = valid[min(idx, len(valid) - 1)]
    xyz = E.load_pcd_xyz(f["pcd"])
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    cloud.paint_uniform_color([0.6, 0.7, 0.9])
    geos = [cloud]
    # 板子 (红)
    bd = o3d.geometry.PointCloud(); bd.points = o3d.utility.Vector3dVector(f["inl_lid"])
    bd.paint_uniform_color([1.0, 0.1, 0.1]); geos.append(bd)
    # 相机视锥线框
    O = S["t"]; R = S["R"]
    L = 0.6; W, H = 0.4, 0.3
    corners = np.array([
        O,
        O + R[:, 2]*L + R[:, 0]*W + R[:, 1]*H,
        O + R[:, 2]*L - R[:, 0]*W + R[:, 1]*H,
        O + R[:, 2]*L - R[:, 0]*W - R[:, 1]*H,
        O + R[:, 2]*L + R[:, 0]*W - R[:, 1]*H,
    ])
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(corners)
    ls.lines = o3d.utility.Vector2iVector(
        [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]])
    ls.paint_uniform_color([0.0, 0.6, 0.0]); geos.append(ls)
    # 坐标系
    geos.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.4))
    print("[open3d] 关闭窗口以继续 ...")
    o3d.visualization.draw_geometries(geos)


# ── 2) 单帧高分辨率投影 ───────────────────────────────
def viz_per_frame(frames, S):
    d = os.path.join(OUT, "frames")
    os.makedirs(d, exist_ok=True)
    n = 0
    for i, f in enumerate(frames):
        if f["C_lid"] is None:
            continue
        img = f["img"].copy()
        xyz = E.load_pcd_xyz(f["pcd"])
        m = (xyz[:, 0] > -1) & (np.linalg.norm(xyz, axis=1) < 8.0)
        uv, front, depth = E.project_lidar_to_img(xyz[m], S["R"], S["t"],
                                                  S["K"], S["dist"])
        ok = front & (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & \
             (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
        if ok.any():
            dn = np.clip((depth[ok] - 0.5) / 7.0, 0, 1)
            cmap = plt.cm.turbo(dn)[..., :3] * 255
            for (u, v), c in zip(uv[ok].astype(int), cmap.astype(int)):
                if 0 <= v < img.shape[0] and 0 <= u < img.shape[1]:
                    img[v, u] = c
        buv, bf, _ = E.project_lidar_to_img(f["inl_lid"], S["R"], S["t"],
                                            S["K"], S["dist"])
        bk = bf & (buv[:, 0] >= 0) & (buv[:, 0] < img.shape[1]) & \
             (buv[:, 1] >= 0) & (buv[:, 1] < img.shape[0])
        for u, v in buv[bk].astype(int):
            cv2.circle(img, (u, v), 1, (255, 255, 255), -1)
        hull = cv2.convexHull(f["corners2d"].astype(np.float32))
        cv2.polylines(img, [hull.astype(int)], True, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(d, f"{i:02d}.png"), img)
        n += 1
    print(f"[单帧投影] {d}  共 {n} 张")


# ── 3) 位姿一致性散点 ─────────────────────────────────
def viz_scatter(frames, S):
    R, t = S["R"], S["t"]
    ang, pl, cc, inl = [], [], [], []
    for f in frames:
        if f["C_lid"] is None:
            continue
        a = np.degrees(np.arccos(np.clip(
            np.dot(f["n_lid"], R @ f["n_cam"]), -1, 1)))
        rho_res = 1000 * abs(np.dot(f["n_lid"], f["C_lid"]) - np.dot(f["n_cam"], f["C_cam"])
                             - (R @ f["n_cam"]) @ t)
        ang.append(a); pl.append(rho_res)
        cc.append(f["C_cam"]); inl.append(a < E.RANSAC_N_DEG and rho_res < E.RANSAC_C_M * 1000)
    ang = np.array(ang); pl = np.array(pl); cc = np.array(cc); inl = np.array(inl)

    fig = plt.figure(figsize=(15, 6))
    a1 = fig.add_subplot(1, 2, 1)
    a1.scatter(ang[inl], pl[inl], c="green", s=45, label="内点", alpha=0.8)
    a1.scatter(ang[~inl], pl[~inl], c="red", marker="x", s=100, linewidths=2,
               label="离群")
    a1.axvline(E.RANSAC_N_DEG, color="orange", ls="--", lw=1,
               label=f"法向阈值 {E.RANSAC_N_DEG}°")
    a1.axhline(E.RANSAC_C_M * 1000, color="gray", ls="--", lw=1,
               label=f"平面阈值 {E.RANSAC_C_M*1000:.0f}mm")
    a1.set_xlabel("法向误差 (°)"); a1.set_ylabel("平面偏置误差 (mm)")
    a1.set_title("每帧残差 (法向 vs 平面偏置)")
    a1.legend(fontsize=8); a1.grid(alpha=0.3)

    # 右: 标定位姿的空间分布 (板心在相机系), 颜色=平面残差
    a2 = fig.add_subplot(1, 2, 2, projection="3d")
    sc = a2.scatter(cc[:, 0], cc[:, 1], cc[:, 2], c=pl, cmap="turbo",
                   s=45, edgecolors="k", linewidths=0.3)
    a2.set_xlabel("板心 x (m)"); a2.set_ylabel("板心 y (m)"); a2.set_zlabel("板心 z (m)")
    a2.set_title("标定位姿分布 (颜色=平面残差 mm)")
    fig.colorbar(sc, ax=a2, shrink=0.6, label="平面误差 (mm)")
    plt.tight_layout()
    out = os.path.join(OUT, "pose_consistency.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[散点] {out}")


def main():
    S = load_setup()
    frames = build_frames(S)
    print(f"[重建] {len(frames)} 帧")
    viz_3d(frames, S)
    viz_per_frame(frames, S)
    viz_scatter(frames, S)
    if "--interactive" in sys.argv:
        launch_open3d(frames, S)
    print("\n全部可视化已生成于 results/viz/")


if __name__ == "__main__":
    main()
