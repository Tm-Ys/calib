#!/usr/bin/env python3
"""
相机内参标定 - 从图像文件夹读取
输出: results/intrinsics.json + results/viz/intrinsic_summary.png
依赖: pip install opencv-python numpy matplotlib
"""

import cv2
import numpy as np
import json
import os
import glob
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── 配置────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR   = os.path.join(BASE_DIR, "test2", "test2", "selected_images")
BOARD_SIZE  = (11, 8)
SQUARE_MM   = 50.0
OUTPUT_DIR  = os.path.join(BASE_DIR, "results", "viz")
OUTPUT_JSON = os.path.join(BASE_DIR, "results", "intrinsics.json")
# ───────────────────────────────────────────────────────


def load_images(image_dir):
    paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))
    if not paths:
        paths = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))
    if not paths:
        raise RuntimeError(f"在 {image_dir} 中没有找到图像文件")
    images = []
    for p in paths:
        img = cv2.imread(p)
        if img is not None:
            images.append(img)
    print(f"[加载] 共读取 {len(images)} 张图像")
    return images


def detect_corners(images):
    obj_template = np.zeros(
        (BOARD_SIZE[0] * BOARD_SIZE[1], 1, 3), np.float32)
    for i in range(BOARD_SIZE[1]):
        for j in range(BOARD_SIZE[0]):
            obj_template[i * BOARD_SIZE[0] + j, 0] = [
                j * SQUARE_MM, i * SQUARE_MM, 0.0]
    obj_pts, img_pts, valid_imgs = [], [], []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    for idx, img in enumerate(images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(
            gray, BOARD_SIZE,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ret:
            corners = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1), criteria)
            obj_pts.append(obj_template)
            img_pts.append(corners)
            valid_imgs.append(img)
            print(f"  [OK] 第{idx}张")
        else:
            print(f"  [跳过] 第{idx}张 未检测到棋盘格")
    print(f"[检测] 有效帧: {len(valid_imgs)} / {len(images)}")
    return obj_pts, img_pts, valid_imgs


def calibrate_camera(obj_pts, img_pts, img_size):
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_pts, img_pts, img_size, None, None)
    return rms, K, dist, rvecs, tvecs


def compute_per_frame_rms(obj_pts, img_pts, K, D, rvecs, tvecs):
    errors = []
    for op, ip, rvec, tvec in zip(obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rvec, tvec, K, D)
        err = np.sqrt(np.mean((ip - proj) ** 2))
        errors.append(float(err))
    return errors


def save_json(K, D, rms, per_frame_errors, img_size, n_frames):
    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    result = {
        "image_size": list(img_size),
        "board_size": list(BOARD_SIZE),
        "square_mm": SQUARE_MM,
        "K": K.tolist(),
        "D": D.flatten().tolist(),
        "rms_px": float(rms),
        "n_frames": n_frames,
        "per_frame_errors": per_frame_errors
    }
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"[保存] {OUTPUT_JSON}  RMS={rms:.4f}px")


def save_intrinsic_summary(per_frame_errors, K, D, valid_imgs, rms):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    N = len(per_frame_errors)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    d = D.flatten()
    sample = valid_imgs[N // 2]
    h, w = sample.shape[:2]
    undist = cv2.undistort(sample, K, D)

    fig = plt.figure(figsize=(18, 5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.8])
    ax1 = fig.add_subplot(gs[0])
    ax1.bar(range(N), per_frame_errors, color='steelblue', width=0.8)
    ax1.axhline(np.mean(per_frame_errors), color='red', ls='--',
                lw=1.5, label=f"mean={np.mean(per_frame_errors):.3f}px")
    ax1.axhline(1.0, color='orange', ls=':', lw=1.5, label="1.0px")
    ax1.set_xlabel("Frame"); ax1.set_ylabel("RMS (px)")
    ax1.set_title(f"Intrinsic Reprojection Error\nN={N} frames RMS={rms:.4f}px")
    ax1.legend(); ax1.set_ylim(0, max(max(per_frame_errors) * 1.3, 1.2))

    ax2 = fig.add_subplot(gs[1])
    side = np.concatenate([
        cv2.cvtColor(sample, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(undist, cv2.COLOR_BGR2RGB)
    ], axis=1)
    ax2.imshow(side); ax2.axis('off')
    ax2.set_title(
        f"Left: original | Right: undistorted\n"
        f"fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f} "
        f"D=[{d[0]:.4f}, {d[1]:.4f}, {d[2]:.4f}, {d[3]:.4f}]")
    ax2.text(0.01, 0.97, "Original", transform=ax2.transAxes,
             color='lime', fontsize=9, va='top')
    ax2.text(0.51, 0.97, f"Undistorted RMS={rms:.3f}px",
             transform=ax2.transAxes, color='lime', fontsize=9, va='top')

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "intrinsic_summary.png")
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[可视化] {out}")


def main():
    images = load_images(IMAGE_DIR)
    obj_pts, img_pts, valid_imgs = detect_corners(images)
    if len(valid_imgs) < 3:
        raise RuntimeError(
            f"有效帧太少({len(valid_imgs)}帧)，至少需要3帧")
    h, w = valid_imgs[0].shape[:2]
    rms, K, D, rvecs, tvecs = calibrate_camera(obj_pts, img_pts, (w, h))

    per_frame = compute_per_frame_rms(obj_pts, img_pts, K, D, rvecs, tvecs)
    threshold = 1.0
    good = [i for i, e in enumerate(per_frame) if e < threshold]
    print(f"[过滤] 保留 {len(good)}/{len(obj_pts)} 帧")
    if len(good) < 10:
        good = [i for i, e in enumerate(per_frame) if e < 2.0]
    obj_pts = [obj_pts[i] for i in good]
    img_pts = [img_pts[i] for i in good]
    valid_imgs = [valid_imgs[i] for i in good]

    rms, K, D, rvecs, tvecs = calibrate_camera(obj_pts, img_pts, (w, h))
    per_frame = compute_per_frame_rms(obj_pts, img_pts, K, D, rvecs, tvecs)
    save_json(K, D, rms, per_frame, (w, h), len(valid_imgs))
    save_intrinsic_summary(per_frame, K, D, valid_imgs, rms)

    print(f"\nRMS误差: {rms:.4f} px")
    print(f"fx={K[0,0]:.2f} fy={K[1,1]:.2f}")
    print(f"cx={K[0,2]:.2f} cy={K[1,2]:.2f}")
    print(f"D={D.flatten().tolist()}")


if __name__ == "__main__":
    main()
